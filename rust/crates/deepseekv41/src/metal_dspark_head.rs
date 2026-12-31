//! Host quantization for the DSpark drafter's own FP8 copy of the shared
//! vocabulary head: E4M3 codes and E8M0 scales per 32x32 block.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/dspark_head.zig`
//! (`max_workers`, `quantize`, `blockRows`, `bf16`, `scaleExp`, `e4m3`;
//! both inline host walks). The Metal `Head` buffer, `load` reader and
//! device upload stay device-bound gaps. Labelled adaptation: upstream's
//! bounded worker threads run as one sequential block-row pass; every
//! block is independent, so the codes and scales are identical and no
//! `unsafe` or thread pool is needed.

/// Largest worker count upstream would spawn.
pub const MAX_WORKERS: usize = 16;

/// bf16 `w` `[n][k]` into E4M3 `codes` `[n][k]` and E8M0 `scales`
/// `[n / 32][k / 32]`.
///
/// Upstream: `dspark_head.zig:51  pub fn quantize`.
pub fn quantize(w: &[u16], n: usize, k: usize, codes: &mut [u8], scales: &mut [u8]) {
    let rows = n / 32;
    block_rows(w, k, codes, scales, 0, rows);
}

/// Block rows `[first, last)`: each 32x32 block's scale, then its codes.
///
/// Upstream: `dspark_head.zig:62  fn blockRows`.
pub fn block_rows(
    w: &[u16],
    k: usize,
    codes: &mut [u8],
    scales: &mut [u8],
    first: usize,
    last: usize,
) {
    let cols = k / 32;
    for br in first..last {
        for bc in 0..cols {
            let mut amax: f32 = 0.0;
            for r in 0..32 {
                let row = (br * 32 + r) * k + bc * 32;
                for &b in &w[row..row + 32] {
                    let v = bf16(b).abs();
                    if v > amax || v.is_nan() {
                        amax = v;
                    }
                }
            }
            let e = scale_exp(amax);
            scales[br * cols + bc] = (e + 127) as u8;
            for r in 0..32 {
                let at = (br * 32 + r) * k + bc * 32;
                for i in 0..32 {
                    codes[at + i] = e4m3(ldexp(bf16(w[at + i]), -e));
                }
            }
        }
    }
}

/// bf16 bits to fp32.
///
/// Upstream: `dspark_head.zig:77  fn bf16`.
pub fn bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// `x * 2^e`, exact for the exponents used here (upstream's
/// `std.math.ldexp`).
fn ldexp(x: f32, e: i32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let mut out = x;
    let mut k = e;
    while k > 127 {
        out *= 2f32.powi(127);
        k -= 127;
    }
    while k < -126 {
        out *= 2f32.powi(-126);
        k += 126;
    }
    out * 2f32.powi(k)
}

/// The least power of two 2^e with `amax <= 448 * 2^e`, `e in [-126,
/// 120]` (E8M0 codes 1 to 247; 0 for a zero block).
///
/// Upstream: `dspark_head.zig:82  fn scaleExp`.
pub fn scale_exp(amax: f32) -> i32 {
    if amax.is_nan() || amax <= 0.0 || !amax.is_finite() {
        return 0;
    }
    let mut e: i32 = (amax / 448.0).log2().ceil() as i32;
    while e < 120 && amax > ldexp(448.0, e) {
        e += 1;
    }
    while e > -126 && amax <= ldexp(448.0, e - 1) {
        e -= 1;
    }
    e.clamp(-126, 120)
}

/// E4M3 (the fn form: no infinity, 0x7F NaN) of `v`, nearest even,
/// saturating at 448.
///
/// Upstream: `dspark_head.zig:95  pub fn e4m3`.
pub fn e4m3(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let a = bits & 0x7FFF_FFFF;
    if a >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    if a < 0x3C80_0000 {
        let x = f32::from_bits(a) * 512.0;
        let f = x.floor();
        let d = x - f;
        let q = f as u8;
        let up = d > 0.5 || (d == 0.5 && q & 1 == 1);
        return sign | (q + u8::from(up));
    }
    let r = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20;
    let code = (((r >> 3) - (127 - 7)) << 3) | (r & 7);
    sign | (code.min(0x7E) as u8)
}

#[cfg(test)]
mod tests {
    use super::{bf16, block_rows, e4m3, quantize};
    use crate::engram_rows;

    /// Upstream: `dspark_head.zig:101` test "E4M3 codes round-trip every
    /// finite code and round ties to even".
    #[test]
    fn e4m3_codes_round_trip_every_finite_code_and_round_ties_to_even() {
        for i in 0..256u32 {
            let code = i as u8;
            if code & 0x7F == 0x7F {
                continue;
            }
            assert_eq!(code, e4m3(engram_rows::e4m3(code)));
        }
        assert_eq!(0x38, e4m3(1.0625));
        assert_eq!(0x3A, e4m3(1.1875));
        assert_eq!(0x7E, e4m3(1000.0));
        assert_eq!(0x00, e4m3(f32::from_bits(0x3A00_0000))); // 0x1p-11
        assert_eq!(0x02, e4m3(f32::from_bits(0x3B00_0000) * 2.5));
        assert_eq!(0x81, e4m3(f32::from_bits(0xBB00_0000)));
    }

    /// Upstream: `dspark_head.zig:116` test "a block's scale puts its
    /// largest magnitude at or under 448, and the codes decode within half
    /// a step". Labelled: a deterministic local LCG supplies the finite
    /// samples instead of Zig's `DefaultPrng`.
    #[test]
    fn a_blocks_scale_puts_its_largest_magnitude_at_or_under_448() {
        let n = 64;
        let k = 96;
        let mut state: u32 = 3;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        let mut w = vec![0u16; n * k];
        for (i, b) in w.iter_mut().enumerate() {
            let e = (i % 7) as i32 - 9;
            let v = next() * 2f32.powi(e);
            *b = (v.to_bits() >> 16) as u16;
        }
        let mut codes = vec![0u8; n * k];
        let mut scales = vec![0u8; (n / 32) * (k / 32)];
        quantize(&w, n, k, &mut codes, &mut scales);
        let mut one = vec![0u8; n * k];
        let mut s1 = vec![0u8; (n / 32) * (k / 32)];
        block_rows(&w, k, &mut one, &mut s1, 0, n / 32);
        assert_eq!(one, codes);
        assert_eq!(s1, scales);
        for r in 0..n {
            for i in 0..k {
                let e = scales[(r / 32) * (k / 32) + i / 32] as i32 - 127;
                let got = engram_rows::e4m3(codes[r * k + i]) * 2f32.powi(e);
                let want = bf16(w[r * k + i]);
                assert!(want.abs() <= 448.0 * 2f32.powi(e));
                let step = 2f32.powi(e - 10);
                assert!((got - want).abs() <= (want.abs() / 16.0).max(step));
            }
        }
    }
}
