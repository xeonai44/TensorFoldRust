//! Gemma 4 E-series per-layer inputs on the host at MLX's bf16 steps, and the
//! float64 reference they are checked by.
//!
//! Port of `zig/src/families/gemma4/layer_input.zig` (292 lines).

use crate::config::{EPS, Geometry};
use tensorfold_core::bf16_round;

pub use tensorfold_core::bf16_round::round32 as rn;

// One-row steps match MLX 0.32.4's SHA-256 prints
// (tools/zig/gemma4_e4b_layer_input_oracle.py); M > 1: up to 0.05% off.

/// A weak-typed scalar as MLX multiplies by it: rounded to bf16 first
/// (layer_input.zig:11 scalar).
pub fn scalar(v: f64) -> f32 {
    rn(v as f32)
}

/// The per-layer model tensors as bf16 values (layer_input.zig:16 Model).
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    /// `per_layer_model_projection` `[layers * width, hidden]`.
    pub project: &'a [f32],
    /// `per_layer_projection_norm` `[width]`.
    pub norm: &'a [f32],
}

/// One layer's per-layer block tensors as bf16 values
/// (layer_input.zig:19 Layer).
#[derive(Clone, Copy, Debug)]
pub struct Layer<'a> {
    /// Gate `[width, hidden]`.
    pub gate: &'a [f32],
    /// Projection `[hidden, width]`.
    pub project: &'a [f32],
    /// Post norm `[hidden]`.
    pub norm: &'a [f32],
    pub scalar: f32,
}

/// The most a row's norm axis or a projection's input holds (layer_input.zig
/// :22).
const MAX_HIDDEN: usize = 2560;
const MAX_WIDTH: usize = 256;

/// `simd_sum` on Apple GPUs: the butterfly over lane `^ 1, 2, 4, 8, 16`
/// (layer_input.zig:26).
fn simd_sum(v: &mut [f32; 32]) -> f32 {
    for s in [1usize, 2, 4, 8, 16] {
        let mut next = [0f32; 32];
        for (l, n) in next.iter_mut().enumerate() {
            *n = v[l] + v[l ^ s];
        }
        *v = next;
    }
    v[0]
}

/// MLX 0.32.4's one-row bf16 matmul: 32 lanes x 4 values per 128, fp32 chains,
/// shuffle-down (layer_input.zig:36 dot).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lane = [0f32; 32];
    let mut base = 0usize;
    while base < a.len() {
        for tn in 0..4 {
            for (l, acc) in lane.iter_mut().enumerate() {
                let k = base + l * 4 + tn;
                if k < a.len() {
                    *acc += a[k] * b[k];
                }
            }
        }
        base += 128;
    }
    for s in [16usize, 8, 4, 2, 1] {
        for l in 0..32 - s {
            lane[l] += lane[l + s]; // lane l + s is not yet updated
        }
    }
    lane[0]
}

/// `mx.fast.rms_norm`, one row of at most 4,096: 4-value chains, two
/// `simd_sum`s, correct rsqrt (layer_input.zig:52 rms).
///
/// # Panics
/// A row longer than 4,096.
pub fn rms(x: &mut [f32], w: &[f32]) {
    assert!(x.len() <= 4096, "rms row {} past 4096", x.len());
    let threads = x.len().div_ceil(4);
    let groups = threads.div_ceil(32);
    let mut sums = [0f32; 32];
    for (g, sum) in sums.iter_mut().take(groups).enumerate() {
        let mut lane = [0f32; 32];
        for (l, acc) in lane.iter_mut().enumerate() {
            for i in 0..4 {
                let k = (g * 32 + l) * 4 + i;
                if k < x.len() {
                    *acc += x[k] * x[k];
                }
            }
        }
        *sum = simd_sum(&mut lane);
    }
    let total = simd_sum(&mut sums);
    let mean = total / x.len() as f32 + EPS;
    // metal::precise::rsqrt rounds correctly
    let inv = (1.0 / (mean as f64).sqrt()) as f32;
    for (v, wi) in x.iter_mut().zip(w) {
        *v = rn(wi * rn(*v * inv));
    }
}

/// A subnormal flushed to zero, as the GPU's elementwise kernels read and
/// write them (layer_input.zig:75).
fn ftz(v: f32) -> f32 {
    if v.abs() < f32::MIN_POSITIVE {
        0.0f32.copysign(v)
    } else {
        v
    }
}

/// `rn` of an fp32 result the GPU flushes first (layer_input.zig:80).
fn rnf(v: f32) -> f32 {
    rn(ftz(v))
}

/// Zig 0.17's f32 `std.math.expm1` (musl's expm1f), operation for operation
/// (ports `zmath.hpp`'s `zexpm1`; the f32 tanh below is built from it).
fn zig_expm1(x: f32) -> f32 {
    const O_THRESHOLD: f32 = f32::from_bits(0x42b1_7180);
    const LN2_HI: f32 = f32::from_bits(0x3f31_7180);
    const LN2_LO: f32 = f32::from_bits(0x3717_f7d1);
    const INVLN2: f32 = f32::from_bits(0x3fb8_aa3b);
    const Q1: f32 = f32::from_bits(0xbd08_8868);
    const Q2: f32 = f32::from_bits(0x3acf_3010);
    if x.is_nan() {
        return f32::from_bits(0x7fc0_0000);
    }
    let ux = x.to_bits();
    let hx = ux & 0x7fff_ffff;
    let sign = ux >> 31;
    if ux == 0xff80_0000 {
        return -1.0;
    }
    if hx >= 0x4195_b844 {
        if hx > 0x7f80_0000 {
            return x;
        }
        if sign != 0 {
            return -1.0;
        }
        if x > O_THRESHOLD {
            return x * f32::from_bits(0x7f00_0000);
        }
    }
    let mut hi = 0.0f32;
    let mut lo = 0.0f32;
    let mut c = 0.0f32;
    let k: i32;
    let mut x = x;
    if hx > 0x3eb1_7218 {
        if hx < 0x3f85_1592 {
            if sign == 0 {
                hi = x - LN2_HI;
                lo = LN2_LO;
                k = 1;
            } else {
                hi = x + LN2_HI;
                lo = -LN2_LO;
                k = -1;
            }
        } else {
            let mut kf = INVLN2 * x;
            kf = if sign != 0 { kf - 0.5 } else { kf + 0.5 };
            k = kf as i32;
            let t = k as f32;
            hi = x - t * LN2_HI;
            lo = t * LN2_LO;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if hx < 0x3300_0000 {
        return x;
    } else {
        k = 0;
        let _ = (hi, lo);
    }
    let hfx = 0.5 * x;
    let hxs = x * hfx;
    let r1 = 1.0 + hxs * (Q1 + hxs * Q2);
    let t = 3.0 - r1 * hfx;
    let mut e = hxs * ((r1 - t) / (6.0 - x * t));
    if k == 0 {
        return x - (x * e - hxs);
    }
    e = x * (e - c) - c;
    e -= hxs;
    if k == -1 {
        return 0.5 * (x - e) - 0.5;
    }
    if k == 1 {
        return if x < -0.25 {
            -2.0 * (e - (x + 0.5))
        } else {
            1.0 + 2.0 * (x - e)
        };
    }
    let twopk = f32::from_bits(((0x7f + k) as u32) << 23);
    if !(0..=56).contains(&k) {
        let mut y = x - e + 1.0;
        y = if k == 128 {
            y * 2.0 * f32::from_bits(0x7f00_0000)
        } else {
            y * twopk
        };
        return y - 1.0;
    }
    let uf = f32::from_bits(((0x7f - k) as u32) << 23);
    if k < 23 {
        (x - e + (1.0 - uf)) * twopk
    } else {
        (x - (e + uf) + 1.0) * twopk
    }
}

/// Zig 0.17's f32 `std.math.tanh` (musl's tanhf), operation for operation
/// (ports `zmath.hpp`'s `ztanh`; Rust's libm tanhf gives other bits).
fn zig_tanh(x: f32) -> f32 {
    let u = x.to_bits();
    let ux = u & 0x7fff_ffff;
    let ax = f32::from_bits(ux);
    let t;
    if ux > 0x3f0c_9f54 {
        if ux > 0x4120_0000 {
            t = 1.0 + 0.0 / x;
        } else {
            let e = zig_expm1(2.0 * ax);
            t = 1.0 - 2.0 / (e + 2.0);
        }
    } else if ux > 0x3e82_c578 {
        let e = zig_expm1(2.0 * ax);
        t = e / (e + 2.0);
    } else if ux >= 0x0080_0000 {
        let e = zig_expm1(-2.0 * ax);
        t = -e / (e + 2.0);
    } else {
        t = ax;
    }
    if (u >> 31) != 0 {
        -t
    } else {
        t
    }
}

/// `mlx_lm`'s `gelu_approx` as MLX's bf16 ops (layer_input.zig:85).
pub fn gelu(x_in: f32) -> f32 {
    let x = ftz(x_in);
    let cube = rnf(x * x * x);
    let inner = rnf(x + rnf(scalar(0.044715) * cube));
    let th = rnf(zig_tanh(rnf(scalar(0.7978845608028654) * inner)));
    rnf(rnf(0.5 * x) * rnf(1.0 + th))
}

/// `gelu_approx(x) * up` (layer_input.zig:94).
fn geglu(x: f32, up: f32) -> f32 {
    rn(gelu(x) * up)
}

/// A row's inputs for every layer in `out` `[layers, width]`, from its
/// scaled embedding `h` and its `table` row (layer_input.zig:99).
pub fn inputs(g: Geometry, m: Model<'_>, h: &[f32], table: &[f32], out: &mut [f32]) {
    let width = g.layer_input;
    let scale = scalar(1.0 / (g.hidden as f64).sqrt());
    let token = scalar((width as f64).sqrt());
    let mix = scalar(std::f64::consts::FRAC_1_SQRT_2);
    for l in 0..g.layers {
        let row = &mut out[l * width..][..width];
        for (j, p) in row.iter_mut().enumerate() {
            *p = rn(rn(dot(&m.project[(l * width + j) * g.hidden..][..g.hidden], h)) * scale);
        }
        rms(row, m.norm);
        for (p, t) in row.iter_mut().zip(&table[l * width..][..width]) {
            *p = rn(rn(*p + rn(*t * token)) * mix);
        }
    }
}

/// A layer's per-layer block on residual row `h` `[hidden]`, in place;
/// `input` `[width]`, `scratch` `[width + hidden]` (layer_input.zig:113).
pub fn apply(g: Geometry, l: Layer<'_>, input: &[f32], h: &mut [f32], scratch: &mut [f32]) {
    let (gate, rest) = scratch.split_at_mut(g.layer_input);
    for (j, (v, up)) in gate.iter_mut().zip(input).enumerate() {
        *v = geglu(rn(dot(&l.gate[j * g.hidden..][..g.hidden], h)), *up);
    }
    let x = &mut rest[..g.hidden];
    for (j, v) in x.iter_mut().enumerate() {
        *v = rn(dot(&l.project[j * g.layer_input..][..g.layer_input], gate));
    }
    rms(x, l.norm);
    for (r, v) in h.iter_mut().zip(x.iter()) {
        *r = rn(rn(*r + *v) * l.scalar);
    }
}

/// The one control the reference can leave out (layer_input.zig:124).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    MixSum,
}

/// The same steps in float64, each bf16 rounding one rounding of the float64
/// value; `skip` leaves one out (a control) (layer_input.zig:123 Ref).
#[derive(Clone, Copy, Debug, Default)]
pub struct Ref {
    pub skip: Option<Skip>,
}

impl Ref {
    fn bf(v: f64) -> f64 {
        bf16_round::bf16(v)
    }

    fn dot(a: &[f32], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| f64::from(*x) * y).sum()
    }

    fn rms(x: &mut [f64], w: &[f32]) {
        let ss: f64 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / x.len() as f64 + f64::from(EPS)).sqrt();
        for (v, wi) in x.iter_mut().zip(w) {
            *v = Ref::bf(f64::from(*wi) * Ref::bf(*v * inv));
        }
    }

    fn geglu(x: f64, up: f64) -> f64 {
        let cube = Ref::bf(x * x * x);
        let inner = Ref::bf(x + Ref::bf(Ref::bf(0.044715) * cube));
        let th = Ref::bf((Ref::bf(Ref::bf(0.7978845608028654) * inner)).tanh());
        Ref::bf(Ref::bf(Ref::bf(0.5 * x) * Ref::bf(1.0 + th)) * up)
    }

    pub fn inputs(self, g: Geometry, m: Model<'_>, h: &[f64], table: &[f32], out: &mut [f64]) {
        let width = g.layer_input;
        let scale = Ref::bf(1.0 / (g.hidden as f64).sqrt());
        let token = Ref::bf((width as f64).sqrt());
        let mix = Ref::bf(std::f64::consts::FRAC_1_SQRT_2);
        for l in 0..g.layers {
            let row = &mut out[l * width..][..width];
            for (j, p) in row.iter_mut().enumerate() {
                *p = Ref::bf(
                    Ref::bf(Ref::dot(
                        &m.project[(l * width + j) * g.hidden..][..g.hidden],
                        h,
                    )) * scale,
                );
            }
            Ref::rms(row, m.norm);
            for (p, t) in row.iter_mut().zip(&table[l * width..][..width]) {
                let sum = if self.skip == Some(Skip::MixSum) {
                    *p + Ref::bf(f64::from(*t) * token)
                } else {
                    Ref::bf(*p + Ref::bf(f64::from(*t) * token))
                };
                *p = Ref::bf(sum * mix);
            }
        }
    }

    pub fn apply(g: Geometry, l: Layer<'_>, input: &[f64], h: &mut [f64]) {
        assert!(g.layer_input <= MAX_WIDTH && g.hidden <= MAX_HIDDEN);
        let mut gate = [0f64; MAX_WIDTH];
        for (j, (v, up)) in gate[..g.layer_input].iter_mut().zip(input).enumerate() {
            *v = Ref::geglu(
                Ref::bf(Ref::dot(&l.gate[j * g.hidden..][..g.hidden], h)),
                *up,
            );
        }
        let mut x = [0f64; MAX_HIDDEN];
        for (j, v) in x[..g.hidden].iter_mut().enumerate() {
            *v = Ref::bf(Ref::dot(
                &l.project[j * g.layer_input..][..g.layer_input],
                &gate[..g.layer_input],
            ));
        }
        Ref::rms(&mut x[..g.hidden], l.norm);
        for (r, v) in h.iter_mut().zip(&x[..g.hidden]) {
            *r = Ref::bf(Ref::bf(*r + v) * f64::from(l.scalar));
        }
    }
}

/// The worst column's difference in its own largest magnitude, the aggregate
/// RMS, and how many values differ at all (layer_input.zig:221 Spread).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub worst: f64,
    pub rms: f64,
    pub differing: usize,
}

pub fn spread(host: &[f32], want: &[f64], cols: usize) -> Spread {
    let mut worst: f64 = 0.0;
    let mut sq: f64 = 0.0;
    let mut ref_sq: f64 = 0.0;
    let mut differing: usize = 0;
    for c in 0..cols {
        let mut top: f64 = 0.0;
        let mut diff: f64 = 0.0;
        let mut i = c;
        while i < host.len() {
            top = top.max(want[i].abs());
            let d = (f64::from(host[i]) - want[i]).abs();
            diff = diff.max(d);
            sq += d * d;
            ref_sq += want[i] * want[i];
            if d != 0.0 {
                differing += 1;
            }
            i += cols;
        }
        worst = worst.max(diff / top);
    }
    Spread {
        worst,
        rms: (sq / ref_sq).sqrt(),
        differing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::test_rng::Rng;

    /// A tiny E-series geometry: two cache-reading layers of four, a
    /// per-layer input of 16 on a hidden width of 32 (layer_input.zig:178).
    const TINY: Geometry = Geometry {
        name: "tiny",
        hidden: 32,
        layers: 4,
        intermediate: 64,
        query_heads: 2,
        sliding_kv_heads: 1,
        global_kv_heads: 1,
        sliding_window: 512,
        layer_input: 16,
        shared_layers: 2,
        keys_are_values: false,
    };
    const ROWS: usize = 48;

    /// bf16 values uniform in (-span, span), scaled by fan-in
    /// (layer_input.zig:182 fill; the port's generator replaces Zig's
    /// DefaultPrng stream, recorded).
    fn fill(rng: &mut Rng, v: &mut [f32], span: f32) {
        for x in v {
            *x = rn(((rng.less_than(2_000_001) as f32 / 1_000_000.0) - 1.0) * span);
        }
    }

    struct Fixture {
        project: Vec<f32>,
        norm: Vec<f32>,
        gate: Vec<Vec<f32>>,
        back: Vec<Vec<f32>>,
        post: Vec<Vec<f32>>,
        scalar: Vec<f32>,
        h: Vec<f32>,
        table: Vec<f32>,
    }

    impl Fixture {
        fn init() -> Fixture {
            let mut rng = Rng::new(1222);
            let width = TINY.layer_input;
            let mut project = vec![0f32; TINY.layers * width * TINY.hidden];
            fill(&mut rng, &mut project, 1.0 / (TINY.hidden as f32).sqrt());
            let mut norm = vec![0f32; width];
            fill(&mut rng, &mut norm, 2.0);
            let mut gate = Vec::new();
            let mut back = Vec::new();
            let mut post = Vec::new();
            let mut scalar = Vec::new();
            for _ in 0..TINY.layers {
                gate.push(vec![0f32; width * TINY.hidden]);
                back.push(vec![0f32; TINY.hidden * width]);
                post.push(vec![0f32; TINY.hidden]);
                fill(
                    &mut rng,
                    gate.last_mut().unwrap(),
                    1.0 / (TINY.hidden as f32).sqrt(),
                );
                fill(
                    &mut rng,
                    back.last_mut().unwrap(),
                    1.0 / (width as f32).sqrt(),
                );
                fill(&mut rng, post.last_mut().unwrap(), 2.0);
                scalar.push(rn(0.25 + rng.less_than(1_000_001) as f32 / 1_000_000.0));
            }
            let mut h = vec![0f32; ROWS * TINY.hidden];
            fill(&mut rng, &mut h, 6.0);
            let mut table = vec![0f32; ROWS * TINY.layers * width];
            fill(&mut rng, &mut table, 0.5);
            Fixture {
                project,
                norm,
                gate,
                back,
                post,
                scalar,
                h,
                table,
            }
        }

        fn model(&self) -> Model<'_> {
            Model {
                project: &self.project,
                norm: &self.norm,
            }
        }

        fn layer(&self, i: usize) -> Layer<'_> {
            Layer {
                gate: &self.gate[i],
                project: &self.back[i],
                norm: &self.post[i],
                scalar: self.scalar[i],
            }
        }
    }

    /// Upstream's first walk (layer_input.zig:245): the per-layer inputs of a
    /// row follow the float64 reference on the same bf16 steps.
    #[test]
    fn the_per_layer_inputs_follow_the_reference() {
        let f = Fixture::init();
        let n = TINY.layers * TINY.layer_input;
        let mut host = vec![0f32; ROWS * n];
        let mut want = vec![0f64; ROWS * n];
        let mut control = vec![0f64; ROWS * n];
        for r in 0..ROWS {
            let h = &f.h[r * TINY.hidden..][..TINY.hidden];
            let h64: Vec<f64> = h.iter().map(|v| f64::from(*v)).collect();
            let table = &f.table[r * n..][..n];
            inputs(TINY, f.model(), h, table, &mut host[r * n..][..n]);
            Ref::default().inputs(TINY, f.model(), &h64, table, &mut want[r * n..][..n]);
            Ref {
                skip: Some(Skip::MixSum),
            }
            .inputs(TINY, f.model(), &h64, table, &mut control[r * n..][..n]);
        }
        let s = spread(&host, &want, n);
        // a rounding flipped by the f32 accumulation order moves a value by
        // one bf16 step, at most 2^-7 of it
        assert!(s.worst <= 0.0078125, "worst {}", s.worst);
        assert!(s.rms <= 0.001953125, "rms {}", s.rms);
        assert!(s.differing * 50 <= host.len(), "differing {}", s.differing);
        // the same reference without the sum's rounding is a different
        // computation: far more values differ
        let c = spread(&host, &control, n);
        assert!(
            c.differing > 4 * s.differing && c.differing * 10 > host.len(),
            "control differing {}",
            c.differing
        );
    }

    /// Upstream's second walk (layer_input.zig:269): the per-layer block
    /// follows the float64 reference.
    #[test]
    fn the_per_layer_block_follows_the_reference() {
        let f = Fixture::init();
        let width = TINY.layer_input;
        let mut host = vec![0f32; ROWS * TINY.hidden];
        let mut want = vec![0f64; ROWS * TINY.hidden];
        let mut scratch = vec![0f32; width + TINY.hidden];
        for r in 0..ROWS {
            let stream = &f.h[r * TINY.hidden..][..TINY.hidden];
            let input = &f.table[r * TINY.layers * width..][..width];
            let in64: Vec<f64> = input.iter().map(|v| f64::from(*v)).collect();
            let out = &mut host[r * TINY.hidden..][..TINY.hidden];
            out.copy_from_slice(stream);
            apply(TINY, f.layer(r % TINY.layers), input, out, &mut scratch);
            let rf = &mut want[r * TINY.hidden..][..TINY.hidden];
            for (d, s) in rf.iter_mut().zip(stream) {
                *d = f64::from(*s);
            }
            Ref::apply(TINY, f.layer(r % TINY.layers), &in64, rf);
        }
        let s = spread(&host, &want, TINY.hidden);
        assert!(s.worst <= 0.015625, "worst {}", s.worst);
        assert!(s.rms <= 0.00390625, "rms {}", s.rms);
        assert!(s.differing * 20 <= host.len(), "differing {}", s.differing);
    }
}

/// The host MLX-SHA oracle walks (upstream `layer_input_mlx_test.zig`, three
/// walks at :109, :188 and :303). The MLX prints JSON fixture is copied
/// byte-identically to `fixtures/e4b_layer_input_mlx.json`; the optional full
/// `.bin` oracle output is not committed upstream and this walk skips when it
/// is absent, as Zig's `SkipZigTest` does.
#[cfg(test)]
mod mlx_tests {
    use super::*;
    use crate::config;
    use tensorfold_core::sha2::{Digest as _, Sha256};
    use std::fmt::Write as _;
    use std::path::PathBuf;

    const MLX_FIXTURE: &str = include_str!("../fixtures/e4b_layer_input_mlx.json");
    const MLX_STEPS: [&str; 13] = [
        "projection",
        "scale",
        "rms norm",
        "table scale",
        "sum",
        "mix",
        "gate",
        "gelu",
        "times input",
        "back projection",
        "post rms norm",
        "residual",
        "layer scalar",
    ];

    /// The oracle's generator: splitmix64 of seed + (i + 1) * golden gamma,
    /// the top 24 bits over 2^23 minus one (`layer_input_mlx_test.zig:23`).
    fn uniform(seed: u64, i: usize) -> f32 {
        let mut z = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as u32 as f32) / 8_388_608.0 - 1.0
    }

    fn seeded(id: u64, n: usize, scale: f32, shift: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let v = uniform(0xE4B0_0000 + id, i) * scale;
            out.push(rn(if shift != 0.0 { v + shift } else { v }));
        }
        out
    }

    /// SHA-256 of bf16 values as little-endian u16, in lower-case hex
    /// (`layer_input_mlx_test.zig:96`).
    fn digest(values: &[f32]) -> String {
        let mut sha = Sha256::new();
        for &v in values {
            let b = bf16_round::bits(v);
            sha.update(b.to_le_bytes());
        }
        let mut s = String::with_capacity(64);
        for b in sha.finalize() {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    struct Data {
        h: Vec<f32>,
        project: Vec<f32>,
        norm: Vec<f32>,
        tab: Vec<f32>,
        gate_w: Vec<f32>,
        back_w: Vec<f32>,
        post_w: Vec<f32>,
        layer_scalar: Vec<f32>,
        residual: Vec<f32>,
    }

    impl Data {
        fn init(hidden: usize, width: usize, layers: usize, tokens: usize) -> Data {
            Data {
                h: seeded(1, tokens * hidden, 3.0, 0.0),
                project: seeded(2, layers * width * hidden, 0.03, 0.0),
                norm: seeded(3, width, 0.5, 1.0),
                tab: seeded(4, tokens * layers * width, 0.08, 0.0),
                gate_w: seeded(5, layers * width * hidden, 0.05, 0.0),
                back_w: seeded(6, layers * hidden * width, 0.1, 0.0),
                post_w: seeded(7, layers * hidden, 0.5, 1.0),
                layer_scalar: seeded(8, layers, 0.4, 0.5),
                residual: seeded(9, tokens * layers * hidden, 12.0, 0.0),
            }
        }

        fn model(&self) -> Model<'_> {
            Model {
                project: &self.project,
                norm: &self.norm,
            }
        }

        fn layer(&self, l: usize, width: usize, hidden: usize) -> Layer<'_> {
            Layer {
                gate: &self.gate_w[l * width * hidden..][..width * hidden],
                project: &self.back_w[l * hidden * width..][..hidden * width],
                norm: &self.post_w[l * hidden..][..hidden],
                scalar: self.layer_scalar[l],
            }
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Miss {
        differ: usize,
        total: usize,
        worst: f32,
    }

    impl Miss {
        fn add(&mut self, got: &[f32], want: &[f32]) {
            for (&g, &w) in got.iter().zip(want) {
                self.total += 1;
                if g.to_bits() != w.to_bits() && !(g == 0.0 && w == 0.0) {
                    self.differ += 1;
                }
                self.worst = self.worst.max((g - w).abs());
            }
        }
    }

    struct Reader {
        u16s: Vec<u16>,
        at: usize,
    }

    impl Reader {
        fn take(&mut self, n: usize) -> Vec<f32> {
            let out: Vec<f32> = self.u16s[self.at..self.at + n]
                .iter()
                .map(|&b| bf16_round::value(b))
                .collect();
            self.at += n;
            out
        }
    }

    fn want(digests: &serde_json::Value, t: usize, l: usize, i: usize) -> &str {
        digests["layers"][t][l][i].as_str().unwrap()
    }

    fn run_step0(
        own: &mut [f32],
        hidden: usize,
        width: usize,
        project: &[f32],
        h: &[f32],
        l: usize,
        scale_h: f32,
    ) {
        for j in 0..width {
            let v = rn(dot(&project[(l * width + j) * hidden..][..hidden], h));
            own[j] = v;
        }
        for j in 0..width {
            let v = own[j];
            own[hidden + j] = rn(v * scale_h);
        }
    }

    /// Mirrors `layer_input_mlx_test.zig:109` test "the host's own steps have
    /// the SHA-256 prints of MLX's outputs at the E4B's shapes, and its GELU
    /// for every bf16".
    #[test]
    fn the_hosts_own_steps_have_the_sha256_prints_of_mlxs_outputs_at_the_e4b_shapes_and_its_gelu_for_every_bf16()
    {
        let prints: serde_json::Value = serde_json::from_str(MLX_FIXTURE).unwrap();
        let digests = &prints["digests"];
        let hidden = 2560usize;
        let width = 256usize;
        let layers = digests["layers"][0].as_array().unwrap().len();
        let tokens = digests["layers"].as_array().unwrap().len();
        let steps = digests["steps"].as_array().unwrap();
        assert_eq!(13, steps.len());
        assert_eq!(MLX_STEPS.as_slice(), steps.iter().map(|v| v.as_str().unwrap()).collect::<Vec<_>>().as_slice());

        let mut finite: Vec<f32> = Vec::with_capacity(1 << 16);
        for pattern in 0..=u16::MAX {
            let x = bf16_round::value(pattern);
            if !x.is_finite() {
                continue;
            }
            finite.push(gelu(x));
        }
        assert_eq!(
            digests["gelu_finite"].as_str().unwrap(),
            digest(&finite)
        );

        let d = Data::init(hidden, width, layers, tokens);
        let model = d.model();
        let mut geo = config::E4B;
        geo.layers = layers;
        let scale_h = scalar(1.0 / (hidden as f64).sqrt());
        let token = scalar((width as f64).sqrt());
        let mix = scalar(std::f64::consts::FRAC_1_SQRT_2);
        let mut own = vec![0f32; 13 * hidden];
        let mut whole = vec![0f32; layers * width];
        let mut scratch = vec![0f32; hidden + width];
        let lens = [width; 9];
        let hidden_lens = [hidden; 4];
        for t in 0..tokens {
            let hrow = &d.h[t * hidden..][..hidden];
            inputs(
                geo,
                model,
                hrow,
                &d.tab[t * layers * width..][..layers * width],
                &mut whole,
            );
            for l in 0..layers {
                let res = &d.residual[(t * layers + l) * hidden..][..hidden];
                let layer = d.layer(l, width, hidden);
                run_step0(&mut own, hidden, width, &d.project, hrow, l, scale_h);
                own.copy_within(hidden..hidden + width, 2 * hidden);
                rms(&mut own[2 * hidden..][..width], &d.norm);
                for j in 0..width {
                    let v = d.tab[(t * layers + l) * width + j];
                    own[3 * hidden + j] = rn(v * token);
                }
                for j in 0..width {
                    own[4 * hidden + j] = rn(own[2 * hidden + j] + own[3 * hidden + j]);
                }
                for j in 0..width {
                    own[5 * hidden + j] = rn(own[4 * hidden + j] * mix);
                }
                for j in 0..width {
                    own[6 * hidden + j] =
                        rn(dot(&layer.gate[j * hidden..][..hidden], res));
                }
                for j in 0..width {
                    own[7 * hidden + j] = gelu(own[6 * hidden + j]);
                }
                for j in 0..width {
                    own[8 * hidden + j] = rn(own[7 * hidden + j] * own[5 * hidden + j]);
                }
                let up: Vec<f32> = own[8 * hidden..][..width].to_vec();
                for j in 0..hidden {
                    own[9 * hidden + j] =
                        rn(dot(&layer.project[j * width..][..width], &up));
                }
                own.copy_within(9 * hidden..9 * hidden + hidden, 10 * hidden);
                rms(&mut own[10 * hidden..][..hidden], layer.norm);
                for j in 0..hidden {
                    own[11 * hidden + j] = rn(res[j] + own[10 * hidden + j]);
                }
                for j in 0..hidden {
                    own[12 * hidden + j] = rn(own[11 * hidden + j] * layer.scalar);
                }
                for (i, n) in lens.iter().copied().enumerate().chain(
                    hidden_lens.iter().copied().enumerate().map(|(i, n)| (i + 9, n)),
                ) {
                    let got = digest(&own[i * hidden..][..n]);
                    assert_eq!(
                        want(digests, t, l, i),
                        got,
                        "first step that differs from MLX: token {t}, layer {l}, step {i} ({})",
                        MLX_STEPS[i]
                    );
                }
                assert_eq!(
                    want(digests, t, l, 5),
                    digest(&whole[l * width..][..width])
                );
                let mut row = res.to_vec();
                let input: Vec<f32> = own[5 * hidden..][..width].to_vec();
                apply(geo, layer, &input, &mut row, &mut scratch);
                assert_eq!(want(digests, t, l, 12), digest(&row));
            }
        }
    }

    /// Mirrors `layer_input_mlx_test.zig:188` test "fed MLX's outputs, the
    /// host's steps equal them bit for bit at the E4B's shapes, and its GELU
    /// for every bf16". The full oracle `.bin` is optional and uncommitted;
    /// when absent the walk returns early (Zig's `SkipZigTest`).
    #[test]
    fn fed_mlxs_outputs_the_hosts_steps_equal_them_bit_for_bit_at_the_e4b_shapes_and_its_gelu_for_every_bf16()
    {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tools/zig/fixtures/e4b_layer_input_mlx.bin");
        let bytes = match std::fs::read(&fixture) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "skipping full MLX oracle walk: {} is absent (generate with gemma4_e4b_layer_input_oracle.py --full)",
                    fixture.display()
                );
                return;
            }
            Err(e) => panic!("read {}: {e}", fixture.display()),
        };
        assert_eq!(b"E4BL", &bytes[0..4]);
        let head: Vec<u32> = bytes[4..24]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let hidden = head[1] as usize;
        let width = head[2] as usize;
        let layers = head[3] as usize;
        let tokens = head[4] as usize;
        assert_eq!(1, head[0]);
        assert_eq!(2560, hidden);
        assert_eq!(256, width);
        let u16s: Vec<u16> = bytes[24..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let mut reader = Reader { u16s, at: 0 };

        // GELU over every bf16 pattern
        let table = reader.take(1 << 16);
        let mut gelu_miss = Miss::default();
        for (pattern, &w) in table.iter().enumerate() {
            let x = bf16_round::value(pattern as u16);
            if !x.is_finite() {
                continue;
            }
            gelu_miss.add(&[gelu(x)], &[w]);
        }
        eprintln!("gelu: {} of {} finite bf16 differ", gelu_miss.differ, gelu_miss.total);
        assert_eq!(0, gelu_miss.differ);

        let d = Data::init(hidden, width, layers, tokens);
        let mut geo = config::E4B;
        geo.layers = layers;
        let scale_h = scalar(1.0 / (hidden as f64).sqrt());
        let token = scalar((width as f64).sqrt());
        let mix = scalar(std::f64::consts::FRAC_1_SQRT_2);
        let mut miss = [Miss::default(); 13];
        let mut whole_inputs = Miss::default();
        let mut whole_block = Miss::default();
        let mut buf = vec![0f32; hidden + width];
        for t in 0..tokens {
            let hrow = &d.h[t * hidden..][..hidden];
            let mut end_to_end = vec![0f32; layers * width];
            inputs(
                geo,
                d.model(),
                hrow,
                &d.tab[t * layers * width..][..layers * width],
                &mut end_to_end,
            );
            for l in 0..layers {
                let proj = reader.take(width);
                let scaled = reader.take(width);
                let normed = reader.take(width);
                let tok = reader.take(width);
                let summed = reader.take(width);
                let final_ = reader.take(width);
                let mine = &mut buf[..width];
                for j in 0..width {
                    mine[j] = rn(dot(&d.project[(l * width + j) * hidden..][..hidden], hrow));
                }
                miss[0].add(mine, &proj);
                for j in 0..width {
                    mine[j] = rn(proj[j] * scale_h);
                }
                miss[1].add(mine, &scaled);
                mine.copy_from_slice(&scaled);
                rms(mine, &d.norm);
                miss[2].add(mine, &normed);
                for j in 0..width {
                    mine[j] = rn(d.tab[(t * layers + l) * width + j] * token);
                }
                miss[3].add(mine, &tok);
                for j in 0..width {
                    mine[j] = rn(normed[j] + tok[j]);
                }
                miss[4].add(mine, &summed);
                for j in 0..width {
                    mine[j] = rn(summed[j] * mix);
                }
                miss[5].add(mine, &final_);
                whole_inputs.add(&end_to_end[l * width..][..width], &final_);
                // the block of this layer on the oracle's residual row
                let gate = reader.take(width);
                let act = reader.take(width);
                let up = reader.take(width);
                let back = reader.take(hidden);
                let post = reader.take(hidden);
                let added = reader.take(hidden);
                let out = reader.take(hidden);
                let res = &d.residual[(t * layers + l) * hidden..][..hidden];
                let layer = d.layer(l, width, hidden);
                for j in 0..width {
                    mine[j] = rn(dot(&layer.gate[j * hidden..][..hidden], res));
                }
                miss[6].add(mine, &gate);
                for j in 0..width {
                    mine[j] = gelu(gate[j]);
                }
                miss[7].add(mine, &act);
                for j in 0..width {
                    mine[j] = rn(act[j] * final_[j]);
                }
                miss[8].add(mine, &up);
                let wide = &mut buf[width..];
                for j in 0..hidden {
                    wide[j] = rn(dot(&layer.project[j * width..][..width], &up));
                }
                miss[9].add(wide, &back);
                wide.copy_from_slice(&back);
                rms(wide, layer.norm);
                miss[10].add(wide, &post);
                for j in 0..hidden {
                    wide[j] = rn(res[j] + post[j]);
                }
                miss[11].add(wide, &added);
                for j in 0..hidden {
                    wide[j] = rn(added[j] * layer.scalar);
                }
                miss[12].add(wide, &out);
                let mut row = res.to_vec();
                let mut scratch = vec![0f32; hidden + width];
                apply(geo, layer, &final_, &mut row, &mut scratch);
                whole_block.add(&row, &out);
            }
        }
        for (name, m) in MLX_STEPS.iter().zip(miss.iter()) {
            eprintln!(
                "{name}: {} of {} differ (worst {:.2e})",
                m.differ, m.total, m.worst
            );
        }
        eprintln!(
            "inputs(): {} of {} differ; apply(): {} of {} differ",
            whole_inputs.differ, whole_inputs.total, whole_block.differ, whole_block.total
        );
        for m in miss {
            assert_eq!(0, m.differ);
        }
        assert_eq!(0, whole_inputs.differ);
        assert_eq!(0, whole_block.differ);
    }

    /// Mirrors `layer_input_mlx_test.zig:303` test "the float64 reference
    /// holds the real shapes, and the host's distance from it is a stated
    /// bound, not equality".
    #[test]
    fn the_float64_reference_holds_the_real_shapes_and_the_hosts_distance_from_it_is_a_stated_bound_not_equality()
    {
        let hidden = 2560usize;
        let width = 256usize;
        let layers = 3usize;
        let tokens = 4usize;
        let mut geo = config::E4B;
        geo.layers = layers;
        let h = seeded(1, tokens * hidden, 3.0, 0.0);
        let project = seeded(2, layers * width * hidden, 0.03, 0.0);
        let norm = seeded(3, width, 0.5, 1.0);
        let tab = seeded(4, tokens * layers * width, 0.08, 0.0);
        let model = Model {
            project: &project,
            norm: &norm,
        };
        let n = layers * width;
        let mut host = vec![0f32; tokens * n];
        let mut want64 = vec![0f64; tokens * n];
        for t in 0..tokens {
            let h64: Vec<f64> = h[t * hidden..][..hidden]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            inputs(
                geo,
                model,
                &h[t * hidden..][..hidden],
                &tab[t * n..][..n],
                &mut host[t * n..][..n],
            );
            Ref::default().inputs(geo, model, &h64, &tab[t * n..][..n], &mut want64[t * n..][..n]);
        }
        let s = spread(&host, &want64, n);
        eprintln!(
            "real-shape inputs against float64: worst column {:.2e}, rms {:.2e}, {} of {} differ",
            s.worst, s.rms, s.differing, host.len()
        );
        assert!(s.worst <= 0.0078125, "worst {}", s.worst);
        assert!(s.rms <= 0.001953125, "rms {}", s.rms);
        assert!(s.differing * 50 <= host.len());

        let gate_w = seeded(5, layers * width * hidden, 0.05, 0.0);
        let back_w = seeded(6, layers * hidden * width, 0.1, 0.0);
        let post_w = seeded(7, layers * hidden, 0.5, 1.0);
        let layer_scalar = seeded(8, layers, 0.4, 0.5);
        let residual = seeded(9, tokens * layers * hidden, 12.0, 0.0);
        let mut out_host = vec![0f32; tokens * layers * hidden];
        let mut out_want = vec![0f64; tokens * layers * hidden];
        let mut scratch = vec![0f32; width + hidden];
        for r in 0..tokens * layers {
            let l = r % layers;
            let layer = Layer {
                gate: &gate_w[l * width * hidden..][..width * hidden],
                project: &back_w[l * hidden * width..][..hidden * width],
                norm: &post_w[l * hidden..][..hidden],
                scalar: layer_scalar[l],
            };
            let input = &host[(r / layers) * n + l * width..][..width];
            let in64: Vec<f64> = input.iter().map(|&v| f64::from(v)).collect();
            let row = &mut out_host[r * hidden..][..hidden];
            row.copy_from_slice(&residual[r * hidden..][..hidden]);
            apply(geo, layer, input, row, &mut scratch);
            let refrow = &mut out_want[r * hidden..][..hidden];
            for j in 0..hidden {
                refrow[j] = f64::from(residual[r * hidden + j]);
            }
            Ref::apply(geo, layer, &in64, refrow);
        }
        let b = spread(&out_host, &out_want, hidden);
        eprintln!(
            "real-shape block against float64: worst column {:.2e}, rms {:.2e}, {} of {} differ",
            b.worst, b.rms, b.differing, out_host.len()
        );
        assert!(b.worst <= 0.015625, "worst {}", b.worst);
        assert!(b.rms <= 0.00390625, "rms {}", b.rms);
        assert!(b.differing * 20 <= out_host.len());
    }
}
