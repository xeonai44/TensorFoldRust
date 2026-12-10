//! Independent binary64 QSA RMS and rotary nodes use the exact stored F32
//! frequency table.
//!
//! Port of `zig/src/families/qwen4/qsa_norm_reference.zig` (130 lines). The
//! fixture's random values use the port's SplitMix64, not Zig's `DefaultPrng`
//! (no Zig toolchain is installed to reproduce it; the walks compare error
//! envelopes, never stored oracle bytes).

use crate::cuda_attention;
use crate::rounding_bound::Value;
use tensorfold_core::contract::{self, Accum, Elem, rows};

/// The reference's attention geometry (qsa_norm_reference.zig:8).
pub const GEOMETRY: cuda_attention::Geometry = cuda_attention::Geometry {
    heads: 24,
    kv: 4,
    index_heads: 4,
    index_dim: 128,
    rotary: 64,
    ratio: 8,
    top: 128,
};

/// Which projection the fixture exercises (qsa_norm_reference.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Query,
    Key,
    Index,
    Pool,
}

/// The fixture's inputs and the reference's outputs
/// (qsa_norm_reference.zig:9).
pub struct Fixture {
    pub part: Part,
    pub rows: usize,
    pub inputs: [Vec<u8>; 6],
    pub count: usize,
    pub want: Vec<f64>,
    pub errors: Vec<f64>,
}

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

    /// A float in `[-1, 1)` (upstream's `random().float(f32) * 2 - 1`).
    fn signed(&mut self) -> f32 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (u * 2.0 - 1.0) as f32
    }
}

fn put_f32(bytes: &mut [u8], i: usize, v: f32) {
    bytes[i * 4..][..4].copy_from_slice(&v.to_ne_bytes());
}

fn put_i32(bytes: &mut [u8], i: usize, v: i32) {
    bytes[i * 4..][..4].copy_from_slice(&v.to_ne_bytes());
}

fn read_i32(bytes: &[u8], i: usize) -> i32 {
    i32::from_ne_bytes(bytes[i * 4..][..4].try_into().expect("4 bytes"))
}

impl Fixture {
    /// The fixture for one part over `rows` rows, filled by `fill`.
    pub fn make(part: Part, rows: usize, fill: rows::Fill, seed: u64) -> Fixture {
        let g = GEOMETRY;
        let pool = part == Part::Pool;
        let heads = match part {
            Part::Query => g.heads,
            Part::Key => g.kv,
            Part::Index => g.index_heads,
            Part::Pool => 1,
        };
        let width: usize = if part == Part::Index || pool {
            128
        } else {
            256
        };
        let count = if pool { 4 } else { 6 };
        let lengths: Vec<usize> = if pool {
            vec![(rows + 3) * g.ratio * 128 * 2, 128 * 4, 4, (3 + 32) * 4]
        } else {
            vec![
                rows * g.projection_width() * 2,
                256 * 4,
                256 * 4,
                128 * 4,
                rows * 4,
                (3 + 32) * 4,
            ]
        };
        let mut rng = SplitMix64(seed);
        let mut inputs: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::new());
        for (i, len) in lengths.iter().enumerate() {
            inputs[i] = vec![0u8; *len];
            if i == 0 {
                for d in 0..inputs[0].len() / 2 {
                    let v = if fill == rows::Fill::Stress {
                        (64 + d % 32) as f32
                    } else {
                        rng.signed()
                    };
                    let half = contract::to_bf16(v);
                    inputs[0][d * 2..][..2].copy_from_slice(&half.to_ne_bytes());
                }
            } else if (pool && i == 1) || (!pool && i < 4) {
                for chunk in inputs[i].chunks_exact_mut(4) {
                    chunk.copy_from_slice(&1.0f32.to_ne_bytes());
                }
            }
        }
        let rope_at = if pool { 3 } else { 5 };
        put_f32(&mut inputs[rope_at], 1, 1.0);
        put_f32(&mut inputs[rope_at], 2, 1.0);
        for i in 3..inputs[rope_at].len() / 4 {
            put_f32(
                &mut inputs[rope_at],
                i,
                10000f64.powf(-((i - 3) as f64) / 32.0) as f32,
            );
        }
        if pool {
            put_i32(&mut inputs[2], 0, 3);
        } else {
            for i in 0..inputs[4].len() / 4 {
                put_i32(&mut inputs[4], i, 3 + i as i32);
            }
        }
        if fill == rows::Fill::Nonfinite {
            let start = if pool {
                3 * g.ratio * 128
            } else {
                (rows - 1) * g.projection_width()
            };
            let at = start
                + match part {
                    Part::Query | Part::Pool => 0,
                    Part::Key => 2 * g.heads * 256,
                    Part::Index => 2 * (g.heads + g.kv) * 256,
                };
            for (i, v) in [0x7fc0u16, 0x7f80, 0xff80].into_iter().enumerate() {
                inputs[0][(at + i) * 2..][..2].copy_from_slice(&v.to_ne_bytes());
            }
        }
        let mut f = Fixture {
            part,
            rows,
            inputs,
            count,
            want: Vec::new(),
            errors: Vec::new(),
        };
        let mut want = vec![0f64; rows * heads * width];
        let mut errors = vec![0f64; rows * heads * width];
        f.compute(Accum::None, rows::Order::Sequential, &mut want, &mut errors);
        f.want = want;
        f.errors = errors;
        f
    }

    /// The reference's values and their errors into `out` and `errors`
    /// (qsa_norm_reference.zig:56 compute).
    pub fn compute(&self, acc: Accum, order: rows::Order, out: &mut [f64], errors: &mut [f64]) {
        let g = GEOMETRY;
        let pool = self.part == Part::Pool;
        let width: usize = if self.part == Part::Index || pool {
            128
        } else {
            256
        };
        let heads = match self.part {
            Part::Query => g.heads,
            Part::Key => g.kv,
            Part::Index => g.index_heads,
            Part::Pool => 1,
        };
        let scale = &self.inputs[if pool {
            1
        } else {
            match self.part {
                Part::Query => 1,
                Part::Key => 2,
                Part::Index => 3,
                Part::Pool => unreachable!(),
            }
        }];
        let rope = &self.inputs[if pool { 3 } else { 5 }];
        for r in 0..self.rows {
            for head in 0..heads {
                let mut x: [Value; 256] = std::array::from_fn(|_| Value::exact(0.0));
                let mut squares: [Value; 256] = std::array::from_fn(|_| Value::exact(0.0));
                let mut normed: [Value; 256] = std::array::from_fn(|_| Value::exact(0.0));
                for d in 0..width {
                    if pool {
                        let terms: [Value; 8] = std::array::from_fn(|j| {
                            Value::exact(contract::read(
                                Elem::Bf16,
                                &self.inputs[0],
                                ((r + 3) * g.ratio + j) * 128 + d,
                            ))
                        });
                        x[d] = sum(&terms, acc, order) / Value::exact(8.0);
                        x[d] = x[d].bf();
                    } else {
                        let base = r * g.projection_width()
                            + match self.part {
                                Part::Query => head * 512,
                                Part::Key => 2 * g.heads * 256 + head * 256,
                                Part::Index => 2 * (g.heads + g.kv) * 256 + head * 128,
                                Part::Pool => unreachable!(),
                            };
                        x[d] = Value::exact(contract::read(Elem::Bf16, &self.inputs[0], base + d));
                    }
                    squares[d] = x[d] * x[d];
                }
                let inv = (sum(&squares[..width], acc, order) / Value::exact(width as f64))
                    .add(Value::exact(1e-6f32), Accum::None)
                    .rsqrt();
                for d in 0..width {
                    normed[d] =
                        (x[d] * inv * Value::exact(contract::read(Elem::F32, scale, d))).bf();
                }
                let position: f64 = if pool {
                    ((r + 3) * g.ratio) as f64
                } else {
                    f64::from(read_i32(&self.inputs[4], r))
                };
                for d in 0..width {
                    let mut y = normed[d];
                    if d < 64 {
                        let i = d % 32;
                        let angle = Value::exact(position)
                            * Value::exact(contract::read(Elem::F32, rope, 3 + i));
                        let co = trig(angle, false);
                        let si = trig(angle, true);
                        y = if d < 32 {
                            (normed[d] * co).add(-(normed[d + 32] * si), Accum::None)
                        } else {
                            (normed[d - 32] * si).add(normed[d] * co, Accum::None)
                        };
                    }
                    y = y.bf();
                    let at = (r * heads + head) * width + d;
                    out[at] = y.v;
                    errors[at] = y.e;
                }
            }
        }
    }
}

/// The sine or cosine of an angle with its trigonometric error
/// (qsa_norm_reference.zig:115 trig).
fn trig(x: Value, sine: bool) -> Value {
    let v = if sine { x.v.sin() } else { x.v.cos() };
    let unit = f64::from_bits(1);
    Value {
        v,
        e: x.e + 4.0 * 2f64.powi(-24) + unit,
    }
}

/// The terms' sum at the accumulator and order, with the error envelope
/// (qsa_norm_reference.zig:119 sum).
fn sum(terms: &[Value], acc: Accum, order: rows::Order) -> Value {
    let raw: Vec<f64> = terms.iter().map(|v| v.v).collect();
    let mut e = 0.0;
    let mut mag = 0.0;
    for v in terms {
        e += v.e;
        mag += v.v.abs() + v.e;
    }
    let value = rows::sum_in(acc, order, &raw);
    Value {
        v: value,
        e: if value.is_finite() {
            e + contract::gamma(terms.len() as f64, contract::unit(Accum::F32)) * mag
                + f64::from_bits(1)
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every part computes its rows at the geometry's widths, with finite
    /// values and a non-negative error each.
    #[test]
    fn every_part_computes_its_rows_with_an_error_envelope() {
        for part in [Part::Query, Part::Key, Part::Index, Part::Pool] {
            let f = Fixture::make(part, 2, rows::Fill::Random, 7);
            let heads = match part {
                Part::Query => GEOMETRY.heads,
                Part::Key => GEOMETRY.kv,
                Part::Index => GEOMETRY.index_heads,
                Part::Pool => 1,
            };
            let width = if part == Part::Index || part == Part::Pool {
                128
            } else {
                256
            };
            assert_eq!(f.want.len(), 2 * heads * width, "{part:?}");
            assert!(f.want.iter().all(|v| v.is_finite()), "{part:?}");
            assert!(f.errors.iter().all(|e| *e >= 0.0), "{part:?}");
        }
    }

    /// The error envelope covers the exact value: a stress fill's result is
    /// within its own reported error of a second computation in another order.
    #[test]
    fn the_error_covers_a_reordered_sum() {
        let f = Fixture::make(Part::Query, 1, rows::Fill::Stress, 11);
        let mut other = vec![0f64; f.want.len()];
        let mut other_errors = vec![0f64; f.want.len()];
        f.compute(
            Accum::F32,
            rows::Order::Pairwise,
            &mut other,
            &mut other_errors,
        );
        for (i, (a, b)) in f.want.iter().zip(&other).enumerate() {
            let slack = f.errors[i] + other_errors[i] + 1e-6;
            assert!((a - b).abs() <= slack, "{i}: {a} vs {b} (+- {slack})");
        }
    }

    /// A non-finite fill plants the sentinels the reference reads.
    #[test]
    fn a_nonfinite_fill_reaches_the_sentinels() {
        let f = Fixture::make(Part::Key, 1, rows::Fill::Nonfinite, 3);
        // the planted NaNs are read: some output is not finite
        assert!(f.want.iter().any(|v| !v.is_finite()));
    }
}
