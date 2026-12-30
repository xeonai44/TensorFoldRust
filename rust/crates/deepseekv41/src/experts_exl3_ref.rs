//! Serial DeepSeek V4.1 routed EXL3 experts: the bits the Metal lane must
//! give, from the one-row EXL3 dot and main's.
//!
//! Port of `zig/src/families/deepseek_v41/metal/experts_exl3_ref.zig` (127
//! lines; no upstream tests). Port-added reference math tests pin the
//! Hadamard rotation, bf16 rounding, flush-to-zero arithmetic, clipping
//! epilogue and the reuses of the core EXL3 row dot.
//!
//! Labelled adaptations (same idiom as core `exl3_format` /
//! `exl3_projection_row_ref`):
//! - Rust's `f16` is unstable on the pinned toolchain, so fp16 inputs,
//!   scales and outputs are `u16` bit patterns; conversions go through
//!   `exl3_format::f64_of_f16_bits` / `f64_of_f16_rounded`.
//! - `Work` owns `Vec`s instead of taking an allocator in `init`/`deinit`;
//!   allocation failure aborts in Rust and the buffers are zero-initialised
//!   rather than `undefined` (every slot is overwritten before it is read in
//!   the reference flow).
//! - `Matrix` borrows its slices with a lifetime; upstream's `[]const i16`
//!   and `[]const f16` carry the same lengths unchecked.

use tensorfold_core::exl3_format as fmt;
use tensorfold_core::exl3_projection_row_ref as row;

/// W[k, n] as stored (tiles [k/16][n/16], `width` words each), with fp16
/// input and output scales and no bias.
///
/// Upstream: `experts_exl3_ref.zig:7  pub const Matrix`.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub width: fmt::Width,
    pub book: fmt::Codebook,
    pub trellis: &'a [i16],
    pub su: &'a [u16],
    pub sv: &'a [u16],
}

/// The device's silu(g) = g / (1 + exp(-g)) at every bf16 gate
/// (tf_dsv41_x3_silu): the one value not derived here.
///
/// Upstream: `experts_exl3_ref.zig:10  pub const Silu`.
pub type Silu = [f32; 65536];

/// Metal's fp32 arithmetic flushes subnormal operands and results to a zero
/// of the same sign.
///
/// Upstream: `experts_exl3_ref.zig:13  fn ftz`.
fn ftz(v: f32) -> f32 {
    if v != 0.0 && v.abs() < f32::MIN_POSITIVE {
        0.0_f32.copysign(v)
    } else {
        v
    }
}

fn mul(a: f32, b: f32) -> f32 {
    ftz(ftz(a) * ftz(b))
}

fn add(a: f32, b: f32) -> f32 {
    ftz(ftz(a) + ftz(b))
}

fn sub(a: f32, b: f32) -> f32 {
    ftz(ftz(a) - ftz(b))
}

/// The kernels' fp32 1/sqrt(128).
///
/// Upstream: `experts_exl3_ref.zig:29  const inv`.
const INV: f32 = 0.088_388_346; // exactly f32 0x3db504f3 (Zig's fp32 1/sqrt(128))

/// tf_exl3_hadamard serially: strides 1 to 64, each pair (a, b) becoming
/// (a + b, a - b).
///
/// Upstream: `experts_exl3_ref.zig:33  pub fn hadamard`.
pub fn hadamard(v: &mut [f32; 128]) {
    let mut h: usize = 1;
    while h < 128 {
        for i in 0..128 {
            if i & h == 0 {
                let a = v[i];
                let b = v[i + h];
                v[i] = add(a, b);
                v[i + h] = sub(a, b);
            }
        }
        h *= 2;
    }
}

/// Upstream: `experts_exl3_ref.zig:42  pub fn bf16`.
#[must_use]
pub fn bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return (bits >> 16) as u16;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

/// Upstream: `experts_exl3_ref.zig:48  pub fn fromBf16`.
#[must_use]
pub fn from_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn f16_value(bits: u16) -> f32 {
    fmt::f64_of_f16_bits(bits) as f32
}

fn f16_bits(v: f32) -> u16 {
    fmt::f64_of_f16_rounded(f64::from(v))
}

/// tf_exl3_rotate_in of a bf16 row: fp16(((x * su) rotated) * 1/sqrt(128)),
/// a 128-block at a time.
///
/// Upstream: `experts_exl3_ref.zig:56  pub fn rotIn`.
pub fn rot_in(x: &[u16], su: &[u16], out: &mut [u16]) {
    for b in 0..x.len() / 128 {
        let mut v = [0f32; 128];
        for (i, y) in v.iter_mut().enumerate() {
            *y = mul(from_bf16(x[b * 128 + i]), f16_value(su[b * 128 + i]));
        }
        hadamard(&mut v);
        for (i, y) in v.iter().enumerate() {
            out[b * 128 + i] = f16_bits(mul(*y, INV));
        }
    }
}

/// tf_exl3_rotate_out of fp32 sums written as bf16: ((sums rotated) *
/// 1/sqrt(128)) * sv.
///
/// Upstream: `experts_exl3_ref.zig:66  pub fn rotOut`.
pub fn rot_out(sums: &[f32], sv: &[u16], out: &mut [u16]) {
    for b in 0..sums.len() / 128 {
        let mut v = [0f32; 128];
        v.copy_from_slice(&sums[b * 128..b * 128 + 128]);
        hadamard(&mut v);
        for (i, y) in v.iter().enumerate() {
            out[b * 128 + i] = bf16(mul(mul(*y, INV), f16_value(sv[b * 128 + i])));
        }
    }
}

fn clip(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() { x } else { x.clamp(lo, hi) }
}

/// experts.metal's epilogue: silu(gate clipped above) * up clipped * route
/// weight, to bf16.
///
/// Upstream: `experts_exl3_ref.zig:79  pub fn act`.
pub fn act(g: u16, u: u16, w: f32, limit: f32, silu: &Silu) -> u16 {
    let gc = bf16(clip(from_bf16(g), f32::NEG_INFINITY, limit));
    bf16(mul(
        mul(silu[gc as usize], clip(from_bf16(u), -limit, limit)),
        w,
    ))
}

/// One rotated row through `m` (k = x.len, n = sums.len):
/// exl3_projection_row_ref's serial dot over every tile column.
///
/// Upstream: `experts_exl3_ref.zig:85  pub fn dot`.
pub fn dot(m: Matrix<'_>, x: &[u16], sums: &mut [f32]) {
    row::dot(m.width, m.book, m.trellis, sums.len() / 16, x, 0, sums);
}

/// Scratch for one pair: rotated rows and sums of either direction.
///
/// Upstream: `experts_exl3_ref.zig:90  pub const Work`.
pub struct Work {
    pub rotated: Vec<u16>,
    pub sums: [Vec<f32>; 2],
    pub out: [Vec<u16>; 2],
}

impl Work {
    /// Upstream: `experts_exl3_ref.zig:95  Work.init`.
    #[must_use]
    pub fn init(hidden: usize, width: usize) -> Work {
        let big = hidden.max(width);
        Work {
            rotated: vec![0u16; big],
            sums: [vec![0f32; big], vec![0f32; big]],
            out: [vec![0u16; big], vec![0u16; big]],
        }
    }
}

/// One pair's gate and up from its token's bf16 row: the slots' sums
/// (gate, up) into `sums`, act [width] bf16.
///
/// Upstream: `experts_exl3_ref.zig:113  pub fn upPair`.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream experts_exl3_ref.upPair's parameter list"
)]
pub fn up_pair(
    gate: Matrix<'_>,
    up: Matrix<'_>,
    x: &[u16],
    w: f32,
    limit: f32,
    silu: &Silu,
    sums: [&mut [f32]; 2],
    out: &mut [u16],
    k: &mut Work,
) {
    let mats = [gate, up];
    for v in 0..2 {
        let m = mats[v];
        let n = x.len();
        rot_in(x, m.su, &mut k.rotated[..n]);
        dot(m, &k.rotated[..n], &mut sums[v][..]);
        rot_out(&sums[v][..], m.sv, &mut k.out[v][..out.len()]);
    }
    for i in 0..out.len() {
        out[i] = act(k.out[0][i], k.out[1][i], w, limit, silu);
    }
}

/// One pair's down from its act row: the slots' sums into `sums`, its bf16
/// output [hidden] into `out`.
///
/// Upstream: `experts_exl3_ref.zig:123  pub fn downPair`.
pub fn down_pair(m: Matrix<'_>, act_row: &[u16], sums: &mut [f32], out: &mut [u16], k: &mut Work) {
    let n = act_row.len();
    rot_in(act_row, m.su, &mut k.rotated[..n]);
    dot(m, &k.rotated[..n], sums);
    rot_out(sums, m.sv, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_one() -> u16 {
        fmt::f64_of_f16_rounded(1.0)
    }

    /// Port-added: the serial Hadamard is the unnormalised ±1 butterfly and
    /// its own inverse up to the factor 128, with flush-to-zero pairs intact.
    #[test]
    fn port_added_hadamard_is_self_inverse_and_spreads_an_impulse() {
        let mut v = [0f32; 128];
        v[0] = 1.0;
        hadamard(&mut v);
        assert!(v.iter().all(|&x| x == 1.0));
        hadamard(&mut v);
        assert_eq!(128.0, v[0]);
        assert!(v[1..].iter().all(|&x| x == 0.0));

        let original: [f32; 128] = std::array::from_fn(|i| (i as f32 - 63.5) / 8.0);
        let mut v = original;
        hadamard(&mut v);
        hadamard(&mut v);
        for (got, want) in v.iter().zip(original) {
            assert_eq!(want * 128.0, *got);
        }
    }

    /// Port-added: bf16 rounds to nearest even, preserves NaN payload high
    /// bits and converts back exactly; arithmetic flushes subnormals with
    /// sign.
    #[test]
    fn port_added_bf16_rounding_and_ftz_edges() {
        assert_eq!(0x3f80, bf16(1.0));
        // tie between 0x3f80 and 0x3f81 rounds to even (0x3f80)
        assert_eq!(0x3f80, bf16(f32::from_bits(0x3f80_8000)));
        // tie between 0x3f81 and 0x3f82 rounds up to even (0x3f82)
        assert_eq!(0x3f82, bf16(f32::from_bits(0x3f81_8000)));
        assert_eq!(1.0, from_bf16(0x3f80));
        let nan = f32::from_bits(0x7fc1_2345);
        assert_eq!(0x7fc1, bf16(nan));
        assert!(from_bf16(0x7fc1).is_nan());

        let tiny = f32::from_bits(1); // smallest positive subnormal
        assert_eq!(0.0, mul(tiny, 1.0));
        assert_eq!(0.0, add(tiny, 0.0));
        assert_eq!(0.0, sub(0.0, tiny));
        assert!(mul(-tiny, 1.0).is_sign_negative());
        assert!(add(-tiny, -0.0).is_sign_negative());
        // a subnormal operand is flushed before the multiply, even beside a
        // huge normal factor
        assert_eq!(0.0, mul(tiny, 1.0e38));
        assert_eq!(0.0, mul(1.0e-39, 1.0e-39));
        // an ordinary product's subnormal result is also flushed
        assert_eq!(0.0, mul(1.0e-20, 1.0e-20));
    }

    /// Port-added: rotIn followed by rotOut with unit scales and fp32 sums
    /// recovers a unit impulse; a 256-entry row rotates both 128-blocks.
    #[test]
    fn port_added_rot_in_and_rot_out_round_trip_an_impulse() {
        let one = f16_one();
        let x = vec![0u16; 128];
        let mut x = x;
        x[0] = bf16(1.0);
        let su = vec![one; 128];
        let mut rotated = vec![0u16; 128];
        rot_in(&x, &su, &mut rotated);
        // Hadamard impulse is all ones; each output rounds inv to fp16.
        let inv_f16 = f16_bits(INV);
        assert!(rotated.iter().all(|&b| b == inv_f16));
        assert_ne!(0, inv_f16);

        let sums: Vec<f32> = rotated.iter().map(|&b| f16_value(b)).collect();
        let sv = vec![one; 128];
        let mut out = vec![0u16; 128];
        rot_out(&sums, &sv, &mut out);
        assert_eq!(bf16(1.0), out[0]);
        assert!(out[1..].iter().all(|&b| b == 0));
        assert_eq!(0x3f80, out[0]);

        // Second block: a two-block row with the impulse in block 1 only.
        let mut x2 = vec![0u16; 256];
        x2[128] = bf16(1.0);
        let su2 = vec![one; 256];
        let mut rot2 = vec![0u16; 256];
        rot_in(&x2, &su2, &mut rot2);
        assert!(rot2[..128].iter().all(|&b| b == 0));
        assert!(rot2[128..].iter().all(|&b| b == inv_f16));
        let sums2: Vec<f32> = rot2.iter().map(|&b| f16_value(b)).collect();
        let sv2 = vec![one; 256];
        let mut out2 = vec![0u16; 256];
        rot_out(&sums2, &sv2, &mut out2);
        assert!(out2[..128].iter().all(|&b| b == 0));
        assert_eq!(0x3f80, out2[128]);
        assert!(out2[129..].iter().all(|&b| b == 0));

        // Clipping in the epilogue: gate above the limit is clipped; NaN
        // stays NaN (bf16 high bits of the NaN preserved).
        let mut table = Box::new([0f32; 65536]);
        table[bf16(0.5) as usize] = 2.0;
        assert_eq!(
            bf16(mul(mul(2.0, 3.0), 0.5)),
            act(bf16(0.5), bf16(3.0), 0.5, 4.0, &table)
        );
        // gate 8 clips to limit 4 -> bf16(4.0), table entry 0 -> 0
        assert_eq!(0, act(bf16(8.0), bf16(3.0), 0.5, 4.0, &table));
        // a NaN gate keeps its bf16 high bits for the table index; a NaN
        // silu entry passes through the epilogue as NaN
        table[bf16(f32::NAN) as usize] = f32::NAN;
        assert!(from_bf16(act(bf16(f32::NAN), bf16(1.0), 1.0, 4.0, &table)).is_nan());
        // up above the limit clips to limit: table[gc]=2, up 8->4, w 0.5 -> 4
        table[bf16(0.5) as usize] = 2.0;
        assert_eq!(bf16(4.0), act(bf16(0.5), bf16(8.0), 0.5, 4.0, &table));
    }

    /// Port-added: `dot` is the core EXL3 serial row dot over its matrices:
    /// a synthetic one-tile matrix matches the explicit unpacked products.
    #[test]
    fn port_added_dot_matches_explicit_unpacked_columns() {
        let width = fmt::Width { halves: 8 };
        let words = width.tile_words();
        let book = fmt::Codebook::Mcg;
        let mut trellis = vec![0i16; words];
        for (i, v) in trellis.iter_mut().enumerate() {
            *v = ((i as i32 * 37 - 1024) % 4096 - 2048) as i16;
        }
        let x: Vec<u16> = (0..16)
            .map(|i| {
                if i % 2 == 0 {
                    fmt::f64_of_f16_rounded(1.0)
                } else {
                    fmt::f64_of_f16_rounded(-0.5)
                }
            })
            .collect();
        let m = Matrix {
            width,
            book,
            trellis: &trellis,
            su: &[],
            sv: &[],
        };
        let mut sums = [0f32; 16];
        dot(m, &x, &mut sums);
        let mut wq = [0u16; 256];
        fmt::unpack(width, book, &trellis, 1, 1, &mut wq);
        for (c, &got) in sums.iter().enumerate() {
            let mut exact = 0f64;
            for (k, &xv) in x.iter().enumerate() {
                exact += f64::from(f16_value(xv)) * f64::from(f16_value(wq[k * 16 + c]));
            }
            assert_eq!(exact as f32, got, "column {c}");
        }
    }
}
