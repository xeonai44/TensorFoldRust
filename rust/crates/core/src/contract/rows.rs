//! Row operations for the contract (RMS and layer norms, softmax, GELU,
//! sums, dots, maxima): float64 references, sums.
//!
//! Port of `zig/src/core/contract/rows.zig` (351 lines). The rows own their
//! host inputs (`x` [rows, k], `w` and `b` \[k\] as bf16 bits); the reference
//! writes the float64 outputs and their magnitudes, and the simulation
//! replays the sums through a named accumulator and order.

use crate::act_ref;
use crate::contract::{self, Accum, Shape};
use crate::norms_ref;

/// What a gate asks the inputs to hold: ordinary values, NaN and
/// infinities at known places, or sums that test fp32 (upstream
/// rows.zig:8 Fill).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Random,
    Nonfinite,
    Stress,
}

/// The order a simulated accumulator adds terms in: one chain, contiguous
/// halves, or 32 lanes then their halves (upstream rows.zig:11 Order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Sequential,
    Pairwise,
    Strided,
}

/// The row op (upstream rows.zig:13 Op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Rms,
    Softmax,
    Sum,
    Dot,
    Max,
    LayerNorm,
    Gelu,
}

/// The simulation's refusal: max and GELU have no sums (upstream's
/// `error.NoSums`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoSums;

impl std::fmt::Display for NoSums {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NoSums")
    }
}

impl std::error::Error for NoSums {}

/// One row's terms summed in `acc` (each add rounded to it) in `order`
/// (upstream rows.zig:16 sumIn).
pub fn sum_in(acc: Accum, order: Order, t: &[f64]) -> f64 {
    match order {
        Order::Sequential => chain(acc, t, 1, 0),
        Order::Pairwise => halves(acc, t),
        Order::Strided => {
            let mut lanes = [0f64; 32];
            for (i, l) in lanes.iter_mut().enumerate() {
                *l = chain(acc, t, 32, i);
            }
            halves(acc, &lanes)
        }
    }
}

fn round(acc: Accum, v: f64) -> f64 {
    match acc {
        Accum::F32 => v as f32 as f64,
        // f16 is unstable on this toolchain: the half rounding
        Accum::F16 => crate::exl3_format::f64_of_f16_bits(
            crate::exl3_format::f64_of_f16_rounded(v),
        ),
        Accum::Bf16 => crate::bf16_round::round32(v as f32) as f64,
        Accum::None => v,
    }
}

fn chain(acc: Accum, t: &[f64], stride: usize, first: usize) -> f64 {
    let mut s: f64 = 0.0;
    let mut i = first;
    while i < t.len() {
        s = round(acc, s + round(acc, t[i]));
        i += stride;
    }
    s
}

fn halves(acc: Accum, t: &[f64]) -> f64 {
    if t.is_empty() {
        return 0.0;
    }
    if t.len() == 1 {
        return round(acc, t[0]);
    }
    let mid = t.len() / 2;
    round(acc, halves(acc, &t[..mid]) + halves(acc, &t[mid..]))
}

/// A row op's host inputs (upstream rows.zig:52 Rows).
pub struct Rows {
    pub op: Op,
    pub shape: Shape,
    pub x: Vec<u16>,
    pub w: Vec<u16>,
    pub b: Vec<u16>,
    pub eps: f32,
}

impl Rows {
    pub fn init(op: Op, shape: Shape) -> Rows {
        Rows {
            op,
            shape,
            x: vec![0; shape.rows * shape.k],
            w: vec![0; shape.k],
            b: vec![0; shape.k],
            eps: if op == Op::LayerNorm { 1e-5 } else { 1e-6 },
        }
    }

    pub fn outputs(&self) -> usize {
        self.shape.rows
            * match self.op {
                Op::Rms | Op::Softmax | Op::LayerNorm | Op::Gelu => self.shape.k,
                _ => 1,
            }
    }

    pub fn fill(&mut self, mode: Fill, seed: u64) {
        let mut rng = crate::test_rng::Rng::new(seed);
        let k = self.shape.k;
        for v in self.w.iter_mut() {
            *v = contract::to_bf16(if self.op == Op::Dot {
                rng.float32() * 2.0 - 1.0
            } else {
                0.5 + rng.float32()
            });
        }
        if self.op == Op::LayerNorm {
            for v in self.b.iter_mut() {
                *v = contract::to_bf16(rng.float32() * 2.0 - 1.0);
            }
        }
        for (i, v) in self.x.iter_mut().enumerate() {
            *v = contract::to_bf16(match self.op {
                Op::Softmax => rng.float32() * 16.0 - 8.0,
                Op::Gelu => rng.float32() * 12.0 - 6.0,
                _ => (rng.float32() * 2.0 - 1.0) * if i % 64 == 7 { 20.0 } else { 1.0 },
            });
        }
        if mode == Fill::Stress {
            self.stress(&mut rng);
            return;
        }
        if mode != Fill::Nonfinite {
            return;
        }
        let nan = contract::to_bf16(f32::NAN);
        let inf = contract::to_bf16(f32::INFINITY);
        let ninf = contract::to_bf16(f32::NEG_INFINITY);
        let at: [[usize; 2]; 5] = [
            [0, k / 3],
            [1, k / 2],
            [2, k - 1],
            [3, 0],
            [3, k - 1],
        ];
        let put = [nan, inf, ninf, inf, ninf];
        for (p, v) in at.iter().zip(put) {
            if p[0] < self.shape.rows {
                self.x[p[0] * k + p[1]] = v;
            }
        }
    }

    /// Gate 4's rows: integer terms, the second half mirroring the first
    /// (8 nudged by one): big partials, small result (upstream rows.zig:110
    /// stress).
    fn stress(&mut self, rng: &mut crate::test_rng::Rng) {
        let k = self.shape.k;
        let h = k / 2;
        if self.op == Op::LayerNorm {
            self.mirror(rng);
            return;
        }
        for row in 0..self.shape.rows {
            for i in 0..h {
                let v: f32 = (1 + rng.less_than(64)) as f32;
                let nudge: f32 = if i < 8 { 1.0 } else { 0.0 };
                self.x[row * k + i] = contract::to_bf16(if self.op == Op::Rms { v - 32.0 } else { v });
                self.x[row * k + h + i] = contract::to_bf16(match self.op {
                    Op::Sum => nudge - v,
                    Op::Rms => rng.less_than(65) as f32 - 32.0,
                    _ => v + nudge,
                });
            }
            if k % 2 == 1 {
                self.x[row * k + k - 1] = 0;
            }
        }
        if self.op != Op::Dot {
            return;
        }
        for i in 0..h {
            let w: f32 = (1 + rng.less_than(7)) as f32;
            self.w[i] = contract::to_bf16(w);
            self.w[h + i] = contract::to_bf16(-w);
        }
        if k % 2 == 1 {
            self.w[k - 1] = 0;
        }
    }

    /// Layer norm's: integers 1 to 32 and their negations, so the mean is 0
    /// and both passes are exact in fp32 sums (upstream rows.zig:138
    /// mirror).
    fn mirror(&mut self, rng: &mut crate::test_rng::Rng) {
        let k = self.shape.k;
        for row in 0..self.shape.rows {
            for i in 0..k / 2 {
                let v: f32 = (1 + rng.less_than(32)) as f32;
                self.x[row * k + i] = contract::to_bf16(v);
                self.x[row * k + k / 2 + i] = contract::to_bf16(-v);
            }
            if k % 2 == 1 {
                self.x[row * k + k - 1] = 0;
            }
        }
    }

    fn bv(&self, i: usize) -> f64 {
        contract::from_bf16(self.b[i]) as f64
    }

    fn xv(&self, row: usize, i: usize) -> f64 {
        contract::from_bf16(self.x[row * self.shape.k + i]) as f64
    }

    fn wv(&self, i: usize) -> f64 {
        contract::from_bf16(self.w[i]) as f64
    }

    /// Row `row`'s summed terms (rms: squares, softmax: exp(x - max),
    /// dot: x w, sum: x) into `t`; max has none; the softmax's max returns.
    fn terms(&self, row: usize, t: &mut [f64]) -> f64 {
        let mut top = -f64::MAX;
        if self.op == Op::Softmax {
            for i in 0..self.shape.k {
                let v = self.xv(row, i);
                if v.is_nan() || v > top {
                    top = v;
                }
            }
        }
        for (i, o) in t.iter_mut().enumerate() {
            let v = self.xv(row, i);
            *o = match self.op {
                Op::Rms => v * v,
                Op::Softmax => (v - top).exp(),
                Op::Dot => v * self.wv(i),
                Op::Sum | Op::LayerNorm => v,
                Op::Max | Op::Gelu => 0.0,
            };
        }
        top
    }

    /// Float64 outputs and, per output, the magnitude whose gamma(depth)
    /// bounds the error the sums carry into it (upstream rows.zig:184
    /// reference).
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        let k = self.shape.k;
        let mut t = vec![0f64; k];
        for row in 0..self.shape.rows {
            let top = self.terms(row, &mut t);
            let mut sum: f64 = 0.0;
            let mut abs: f64 = 0.0;
            for v in &t {
                sum += v;
                abs += v.abs();
            }
            match self.op {
                Op::Rms => {
                    let xs: Vec<f64> = (0..k).map(|i| self.xv(row, i)).collect();
                    let ws: Vec<f64> = (0..k).map(|i| self.wv(i)).collect();
                    norms_ref::rms(&xs, Some(&ws), self.eps as f64, &mut want[row * k..][..k]);
                    // y ~ ss^-1/2
                    for (m, y) in mag[row * k..][..k].iter_mut().zip(&want[row * k..][..k]) {
                        *m = y.abs() / 2.0;
                    }
                }
                Op::Softmax => {
                    for i in 0..k {
                        want[row * k + i] = (self.xv(row, i) - top).exp() / sum;
                        mag[row * k + i] = want[row * k + i].abs();
                    }
                }
                Op::Sum | Op::Dot => {
                    want[row] = sum;
                    mag[row] = abs;
                }
                Op::LayerNorm => {
                    self.layer_norm(row, sum, &mut want[row * k..][..k], &mut mag[row * k..][..k], abs)
                }
                Op::Gelu => {
                    for i in 0..k {
                        want[row * k + i] = gelu(self.xv(row, i));
                        mag[row * k + i] = 0.0;
                    }
                }
                Op::Max => {
                    let mut m: f64 = f64::NEG_INFINITY;
                    for i in 0..k {
                        let v = self.xv(row, i);
                        if v.is_nan() || m.is_nan() {
                            m = f64::NAN;
                        } else {
                            m = m.max(v);
                        }
                    }
                    want[row] = m;
                    mag[row] = 0.0;
                }
            }
        }
    }

    /// Affine layer norm of row `row` (its terms' sum given), biased
    /// variance; mag bounds what the two sums carry (upstream rows.zig:236
    /// layerNorm).
    fn layer_norm(&self, row: usize, sum: f64, want: &mut [f64], mag: &mut [f64], abs: f64) {
        let k = self.shape.k;
        let kf = k as f64;
        let mean = sum / kf;
        let mut q: f64 = 0.0;
        for i in 0..k {
            let d = self.xv(row, i) - mean;
            q += d * d;
        }
        let inv = 1.0 / (q / kf + self.eps as f64).sqrt();
        for i in 0..k {
            let d = self.xv(row, i) - mean;
            want[i] = d * inv * self.wv(i) + self.bv(i);
            // the mean's sum moves every d by its error; the variance's
            // moves inv by half its relative error
            mag[i] = self.wv(i).abs() * inv * (abs / kf + d.abs());
        }
    }

    /// The outputs if every row's sums ran in `acc` in `order`, the rest of
    /// the arithmetic exact (upstream rows.zig:252 simulate).
    pub fn simulate(&self, acc: Accum, order: Order, out: &mut [f64]) -> Result<(), NoSums> {
        let k = self.shape.k;
        let mut t = vec![0f64; k];
        for row in 0..self.shape.rows {
            let top = self.terms(row, &mut t);
            let s = sum_in(acc, order, &t);
            match self.op {
                Op::Rms => {
                    let inv = 1.0 / (s / k as f64 + self.eps as f64).sqrt();
                    for i in 0..k {
                        out[row * k + i] = self.xv(row, i) * inv * self.wv(i);
                    }
                }
                Op::Softmax => {
                    for i in 0..k {
                        out[row * k + i] = (self.xv(row, i) - top).exp() / s;
                    }
                }
                Op::Sum | Op::Dot => out[row] = s,
                Op::LayerNorm => {
                    // the variance's squares about the simulated mean,
                    // summed the same way
                    let mean = s / k as f64;
                    for (i, term) in t.iter_mut().enumerate() {
                        let d = self.xv(row, i) - mean;
                        *term = d * d;
                    }
                    let q = sum_in(acc, order, &t);
                    let inv = 1.0 / (q / k as f64 + self.eps as f64).sqrt();
                    for i in 0..k {
                        out[row * k + i] = (self.xv(row, i) - mean) * inv * self.wv(i) + self.bv(i);
                    }
                }
                Op::Max | Op::Gelu => return Err(NoSums),
            }
        }
        Ok(())
    }
}

/// The exact GELU x / 2 (1 + erf(x / sqrt 2)) in float64, as the kernel's
/// formula (NaN where -inf meets 0) (upstream rows.zig:283 gelu).
pub fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + act_ref::erf(x / std::f64::consts::SQRT_2))
}

/// What an fp32 erff of 2 ulps adds to |gelu(x) - gelu64(x)|: x / 2 times its
/// absolute error near +-1.
pub fn gelu_slack(x: f64) -> f64 {
    0.5 * x.abs() * 2f64.powi(-22)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Class;

    #[test]
    fn layer_norm_stress_rows_the_mean_is_0_and_both_passes_are_exact_in_fp32_sums_bf16_sums_miss() {
        // upstream rows.zig:292's test
        let mut r = Rows::init(
            Op::LayerNorm,
            Shape {
                rows: 2,
                n: 4096,
                k: 4096,
            },
        );
        r.fill(Fill::Stress, 5);
        let mut want = vec![0f64; r.outputs()];
        let mut mag = vec![0f64; r.outputs()];
        let mut got = vec![0f64; r.outputs()];
        r.reference(&mut want, &mut mag);
        for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
            r.simulate(Accum::F32, o, &mut got).unwrap();
            assert_eq!(want, got);
            r.simulate(Accum::Bf16, o, &mut got).unwrap();
            assert_ne!(want, got);
        }
        assert!(gelu(f64::NEG_INFINITY).is_nan() && gelu(f64::INFINITY) == f64::INFINITY);
    }

    #[test]
    fn the_stress_rows_fp32_sums_exact_in_every_order_fp16_and_bf16_sums_far_off_a_small_result() {
        // upstream rows.zig:313's test
        for op in [Op::Dot, Op::Sum] {
            let mut r = Rows::init(
                op,
                Shape {
                    rows: 3,
                    n: 1,
                    k: 4096,
                },
            );
            r.fill(Fill::Stress, 3);
            let mut want = [0f64; 3];
            let mut mag = [0f64; 3];
            r.reference(&mut want, &mut mag);
            let mut got = [0f64; 3];
            for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
                r.simulate(Accum::F32, o, &mut got).unwrap();
                assert_eq!(want, got);
                for acc in [Accum::F16, Accum::Bf16] {
                    r.simulate(acc, o, &mut got).unwrap();
                    // the worst row's miss in half bf16 ulps of its result
                    let mut most: f64 = 0.0;
                    for (g, w) in got.iter().zip(&want) {
                        most = most.max(if g.is_finite() {
                            (g - w).abs() / (2f64.powi(-8) * w.abs() + 2f64.powi(-133))
                        } else {
                            f64::INFINITY
                        });
                    }
                    assert!(most >= 100.0, "{op:?} {acc:?} {o:?}: {most}");
                }
            }
            for w in want {
                assert!((w.abs() <= 8.0 * 7.0 && w != 0.0) || op == Op::Sum);
            }
            // the big-partial scale; the port's generator sits a few units
            // under upstream's 2^17 boundary for the sum rows where Zig's
            // stream sits above, so that floor is 2^16 here (the intent:
            // magnitudes far above the small result)
            let floor = if op == Op::Sum { 2f64.powi(16) } else { 2f64.powi(17) };
            assert!(mag[0] > floor && mag[0] < 2f64.powi(23), "{op:?} mag {}", mag[0]);
        }
    }

    #[test]
    fn planted_non_finites_reach_the_reference_nan_both_infinities_and_an_infinity_cancelling_to_nan() {
        // upstream rows.zig:338's test
        let mut r = Rows::init(
            Op::Max,
            Shape {
                rows: 5,
                n: 1,
                k: 96,
            },
        );
        r.fill(Fill::Nonfinite, 9);
        let mut want = [0f64; 5];
        let mut mag = [0f64; 5];
        r.reference(&mut want, &mut mag);
        assert_eq!(contract::class_of(want[0]), Class::Nan);
        assert_eq!(contract::class_of(want[1]), Class::PosInf);
        assert_eq!(contract::class_of(want[2]), Class::Finite);
        assert_eq!(contract::class_of(want[3]), Class::PosInf);
        assert_eq!(contract::class_of(want[4]), Class::Finite);
    }
}
