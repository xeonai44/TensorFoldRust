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
        v.copysign(0.0)
    } else {
        v
    }
}

/// `rn` of an fp32 result the GPU flushes first (layer_input.zig:80).
fn rnf(v: f32) -> f32 {
    rn(ftz(v))
}

/// `mlx_lm`'s `gelu_approx` as MLX's bf16 ops (layer_input.zig:85).
pub fn gelu(x_in: f32) -> f32 {
    let x = ftz(x_in);
    let cube = rnf(x * x * x);
    let inner = rnf(x + rnf(scalar(0.044715) * cube));
    let th = rnf((rnf(scalar(0.7978845608028654) * inner)).tanh());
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
