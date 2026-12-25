//! Dot products against dense weights for the contract: `x` [rows, k] bf16
//! times `W` [n, k] as the kernel dequantizes it.
//!
//! Port of `zig/src/core/contract/dense.zig` (111 lines).

use crate::contract::rows::{self, Fill, Order};
use crate::contract::{from_bf16, to_bf16, Accum, Shape};
use crate::test_rng::Rng;

/// Dense fixture refusals (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SliceSplitsRow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SliceSplitsRow")
    }
}

impl std::error::Error for Error {}

/// Host inputs: `x` as bf16 bits, `W` as the float64 values the kernel
/// multiplies by; outputs [slices][rows][n].
///
/// Upstream: `dense.zig:7  pub const Dense`.
pub struct Dense {
    pub shape: Shape,
    pub slices: usize,
    pub x: Vec<u16>,
    pub w: Vec<f64>,
}

impl Dense {
    /// Upstream: `dense.zig:14  pub fn init(a, shape, slices)`.
    pub fn init(shape: Shape, slices: usize) -> Result<Dense, Error> {
        if slices == 0 || shape.k % slices != 0 {
            return Err(Error::SliceSplitsRow);
        }
        Ok(Dense {
            shape,
            slices,
            x: vec![0; shape.rows * shape.k],
            w: vec![0.0; shape.n * shape.k],
        })
    }

    /// Upstream: `dense.zig:26  pub fn outputs`.
    pub fn outputs(&self) -> usize {
        self.slices * self.shape.rows * self.shape.n
    }

    /// `x` for a gate: values in [-2, 2), NaN and infinities in rows 0-3, or gate 4's
    /// mirrored multiples of `step`.
    ///
    /// Upstream: `dense.zig:31  pub fn fillX`.
    pub fn fill_x(&mut self, mode: Fill, seed: u64, step: f32) {
        let mut rng = Rng::new(seed);
        let k = self.shape.k;
        for v in &mut self.x {
            *v = to_bf16(rng.float32() * 4.0 - 2.0);
        }
        match mode {
            Fill::Random => {}
            Fill::Nonfinite => {
                let at = [[0usize, k / 3], [1, k / 2], [2, k - 1], [3, 0], [3, k - 1]];
                let put = [
                    to_bf16(f32::NAN),
                    to_bf16(f32::INFINITY),
                    to_bf16(f32::NEG_INFINITY),
                    to_bf16(f32::INFINITY),
                    to_bf16(f32::NEG_INFINITY),
                ];
                for (p, v) in at.into_iter().zip(put) {
                    if p[0] < self.shape.rows {
                        self.x[p[0] * k + p[1]] = v;
                    }
                }
            }
            Fill::Stress => {
                for r in 0..self.shape.rows {
                    for i in 0..k / 2 {
                        let v = step * (1 + rng.less_than(32)) as f32;
                        self.x[r * k + i] = to_bf16(v);
                        self.x[r * k + k / 2 + i] =
                            to_bf16(v + if i < 8 { step } else { 0.0 });
                    }
                }
            }
        }
    }

    fn slice(&self) -> usize {
        self.shape.k / self.slices
    }

    fn terms(&self, s: usize, r: usize, j: usize, t: &mut [f64]) {
        let k = self.shape.k;
        let per = self.slice();
        for (o, i) in t.iter_mut().zip(s * per..) {
            *o = f64::from(from_bf16(self.x[r * k + i])) * self.w[j * k + i];
        }
    }

    /// Upstream: `dense.zig:64  pub fn reference`.
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64]) {
        let mut t = vec![0.0; self.slice()];
        for s in 0..self.slices {
            for r in 0..self.shape.rows {
                for j in 0..self.shape.n {
                    self.terms(s, r, j, &mut t);
                    let mut sum: f64 = 0.0;
                    let mut abs: f64 = 0.0;
                    for &v in &t {
                        sum += v;
                        abs += v.abs();
                    }
                    let o = (s * self.shape.rows + r) * self.shape.n + j;
                    want[o] = sum;
                    mag[o] = abs;
                }
            }
        }
    }

    /// Upstream: `dense.zig:82  pub fn simulate`.
    pub fn simulate(&self, acc: Accum, order: Order, out: &mut [f64]) {
        let mut t = vec![0.0; self.slice()];
        for s in 0..self.slices {
            for r in 0..self.shape.rows {
                for j in 0..self.shape.n {
                    self.terms(s, r, j, &mut t);
                    out[(s * self.shape.rows + r) * self.shape.n + j] =
                        rows::sum_in(acc, order, &t);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `dense.zig:91` test "dense stress rows: integer terms, exact in fp32,
    /// far off in fp16 and bf16".
    #[test]
    fn dense_stress_rows_are_exact_in_fp32_and_far_off_in_half() {
        let mut d = Dense::init(Shape { rows: 2, n: 4, k: 4096 }, 1).unwrap();
        d.fill_x(Fill::Stress, 5, 2.0);
        for j in 0..4 {
            for i in 0..4096 {
                let w = (1 + (i * 7 + j) % 6) as f64;
                d.w[j * 4096 + i] = if i < 2048 {
                    w
                } else {
                    -((1 + ((i - 2048) * 7 + j) % 6) as f64)
                };
            }
        }
        let mut want = [0f64; 8];
        let mut mag = [0f64; 8];
        d.reference(&mut want, &mut mag);
        let mut got = [0f64; 8];
        for o in [Order::Sequential, Order::Pairwise, Order::Strided] {
            d.simulate(Accum::F32, o, &mut got);
            assert_eq!(&want, &got);
            d.simulate(Accum::Bf16, o, &mut got);
            let mut most: f64 = 0.0;
            for (&g, &w) in got.iter().zip(want.iter()) {
                most = most.max((g - w).abs() / (2f64.powi(-8) * w.abs() + 2f64.powi(-133)));
            }
            assert!(most >= 100.0);
        }
    }
}
