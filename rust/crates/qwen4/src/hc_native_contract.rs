//! Native HC contracts bind the real geometry, stored BF16 nodes, F32 norm
//! weights and sum partials.
//!
//! Port of `zig/src/families/qwen4/hc_native_contract.zig`'s fixture half and
//! host methods (the `Case` kernel and backend rig are the device half). The
//! fixture's random values use the port's SplitMix64, not Zig's `DefaultPrng`.

use crate::hc_act_reference as act;
use crate::hc_layout::{self as h, Call, Geometry, Op};
use tensorfold_core::contract::{self, Accum, Elem, Shape, rows};

/// A deterministic random source for the fixture (Zig's `DefaultPrng` is not
/// reproduced).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// A float in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn bf(x: f64) -> f64 {
    f64::from(contract::from_bf16(contract::to_bf16(x as f32)))
}

fn sig(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    (if x < 0.0 { e } else { 1.0 }) / (1.0 + e)
}

/// The native HC fixture: the geometry, the op, the call, its three inputs and
/// the output sizes (hc_native_contract.zig:15).
pub struct Fixture {
    pub geometry: Geometry,
    pub op: Op,
    pub p: Call,
    pub inputs: [Vec<u8>; 3],
    pub count: usize,
    pub output_bytes: usize,
}

impl Fixture {
    /// The fixture over `geometry`, `op` and `shape`, filled by `fill`
    /// (hc_native_contract.zig:22 init).
    ///
    /// # Errors
    /// The layout's refusal.
    pub fn init(
        geometry: Geometry,
        op: Op,
        shape: Shape,
        fill: rows::Fill,
        seed: u64,
    ) -> Result<Fixture, h::HcError> {
        let p = Call {
            rows: shape.rows,
            width: shape.n,
            ..Call::default()
        };
        let sizes = h::sizes(geometry, p, op)?;
        let count: usize = match op {
            Op::Sum => 1,
            Op::Norm => 3,
            Op::Mix | Op::Act => 2,
        };
        let mut f = Fixture {
            geometry,
            op,
            p,
            inputs: std::array::from_fn(|_| Vec::new()),
            count,
            output_bytes: sizes[count],
        };
        let mut rng = SplitMix64(seed);
        for i in 0..count {
            f.inputs[i] = vec![0u8; sizes[i]];
            if op == Op::Norm && i > 0 {
                for chunk in f.inputs[i].chunks_exact_mut(4) {
                    chunk.copy_from_slice(&(0.5 + rng.unit()).to_ne_bytes());
                }
            } else {
                for (j, chunk) in f.inputs[i].chunks_exact_mut(2).enumerate() {
                    let x: f32 = if fill == rows::Fill::Stress {
                        (1 + (rng.next() % 64) as u32) as f32
                    } else {
                        rng.unit() * 16.0 - 8.0
                    };
                    let mut v = contract::to_bf16(x);
                    if fill == rows::Fill::Nonfinite && j < 3 {
                        v = [0x7fc0u16, 0x7f80, 0xff80][j];
                    }
                    chunk.copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
        if fill == rows::Fill::Stress && op == Op::Mix {
            for chunk in f.inputs[0].chunks_exact_mut(2) {
                chunk.copy_from_slice(&contract::to_bf16(16.0).to_ne_bytes());
            }
            for (i, chunk) in f.inputs[1].chunks_exact_mut(2).enumerate() {
                let pattern = [4096.0f32, 1.0, -4096.0, 1.0];
                let v = pattern[(i / geometry.hidden) % geometry.streams];
                chunk.copy_from_slice(&contract::to_bf16(v).to_ne_bytes());
            }
        }
        Ok(f)
    }

    fn input(&self, i: usize, at: usize) -> f64 {
        contract::read(
            if self.op == Op::Norm && i > 0 {
                Elem::F32
            } else {
                Elem::Bf16
            },
            &self.inputs[i],
            at,
        )
    }

    /// The independent reference values and their magnitudes
    /// (hc_native_contract.zig:49 reference).
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64], acc: Accum, order: rows::Order) {
        let g = self.geometry;
        let wide = g.hidden * g.streams;
        for (i, (out, magnitude)) in want.iter_mut().zip(mag.iter_mut()).enumerate() {
            match self.op {
                Op::Sum => {
                    let stream = i % g.streams;
                    let tile = (i / g.streams) % (g.hidden / 256);
                    let row = i / (g.streams * (g.hidden / 256));
                    let mut terms = [0f64; 256];
                    for (d, term) in terms.iter_mut().enumerate() {
                        let x = self.input(0, row * wide + stream * g.hidden + tile * 256 + d);
                        *term = x * x;
                    }
                    *out = rows::sum_in(acc, order, &terms);
                    *magnitude = rows::sum_in(Accum::None, rows::Order::Sequential, &terms);
                }
                Op::Norm => {
                    let row = i / wide;
                    let stream = (i % wide) / g.hidden;
                    let mut ss = 0.0;
                    for j in 0..g.hidden / 256 {
                        ss += self.input(1, (row * (g.hidden / 256) + j) * g.streams + stream);
                    }
                    *out = self.input(0, i) * self.input(2, i % wide)
                        / (ss / g.hidden as f64 + f64::from(self.p.eps)).sqrt();
                    *magnitude = out.abs();
                }
                Op::Mix => {
                    let row = i / g.hidden;
                    let d = i % g.hidden;
                    let mut terms = [0f64; 8];
                    *magnitude = 0.0;
                    for (s, term) in terms[..g.streams].iter_mut().enumerate() {
                        let at = row * wide + s * g.hidden + d;
                        *term = bf(bf(sig(self.input(0, at))) * self.input(1, at));
                        *magnitude += term.abs() / g.streams as f64;
                    }
                    *out = rows::sum_in(acc, order, &terms[..g.streams]) / g.streams as f64;
                }
                Op::Act => {
                    let x = self.input(0, i);
                    *out = act::point(x, self.input(1, i));
                    *magnitude = out.abs();
                }
            }
        }
    }
}

/// Output elements the case checks: f32 for a sum, bf16 otherwise
/// (hc_native_contract.zig:166 count).
pub fn count(f: &Fixture) -> usize {
    f.output_bytes / if f.op == Op::Sum { 4 } else { 2 }
}

/// The allowed error of each value: the activation's interval at its inputs
/// (hc_native_contract.zig:176 bounds).
pub fn bounds(f: &Fixture, want: &[f64], allow: &mut [f64]) {
    for (i, limit) in allow.iter_mut().enumerate() {
        let range = act::interval(f.input(0, i), f.input(1, i));
        *limit = (want[i] - range.low)
            .abs()
            .max((want[i] - range.high).abs());
    }
}

/// The activation's interval at each input (hc_native_contract.zig:182
/// intervals).
pub fn intervals(f: &Fixture, low: &mut [f64], high: &mut [f64]) {
    for i in 0..low.len() {
        let range = act::interval(f.input(0, i), f.input(1, i));
        low[i] = range.low;
        high[i] = range.high;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> Geometry {
        Geometry {
            hidden: 512,
            streams: 4,
        }
    }

    /// Every op's reference fills its output with finite values and
    /// non-negative magnitudes, and the activation's bounds bracket it.
    #[test]
    fn every_ops_reference_fills_its_output() {
        let shape = Shape {
            rows: 2,
            n: 5120,
            k: 4,
        };
        for op in [Op::Sum, Op::Norm, Op::Mix] {
            let f = Fixture::init(geometry(), op, shape, rows::Fill::Random, 7).unwrap();
            let n = count(&f);
            assert!(n > 0, "{op:?}");
            let mut want = vec![0f64; n];
            let mut mag = vec![0f64; n];
            f.reference(&mut want, &mut mag, Accum::None, rows::Order::Sequential);
            assert!(want.iter().all(|v| v.is_finite()), "{op:?}");
            assert!(mag.iter().all(|v| *v >= 0.0), "{op:?}");
        }
        // the activation is scalar over its rows, its interval bracketing
        let act_shape = Shape {
            rows: 4,
            n: 64,
            k: 1,
        };
        let f = Fixture::init(geometry(), Op::Act, act_shape, rows::Fill::Random, 9).unwrap();
        let n = count(&f);
        assert_eq!(n, 4 * 64);
        let mut want = vec![0f64; n];
        let mut mag = vec![0f64; n];
        f.reference(&mut want, &mut mag, Accum::None, rows::Order::Sequential);
        let mut allow = vec![0f64; n];
        bounds(&f, &want, &mut allow);
        let mut low = vec![0f64; n];
        let mut high = vec![0f64; n];
        intervals(&f, &mut low, &mut high);
        for i in 0..n {
            assert!(low[i] <= high[i]);
            assert!((want[i] - low[i]).abs() <= allow[i] + 1e-12);
            assert!((want[i] - high[i]).abs() <= allow[i] + 1e-12);
        }
    }
}
