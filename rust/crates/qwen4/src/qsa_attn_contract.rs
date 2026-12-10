//! One independent binary64 attention formula checks the native split-softmax
//! compositions on both backends.
//!
//! Port of `zig/src/families/qwen4/qsa_attn_contract.zig`'s fixture half (the
//! `Case` kernel and backend rig are the device half). The fixture's random
//! values use the port's SplitMix64, not Zig's `DefaultPrng`.

use tensorfold_core::attention_ref;
use tensorfold_core::contract::{self, Accum, Shape, rows};

/// The served geometry and scale (qsa_attn_contract.zig:7-10).
pub const HEADS: usize = 24;
pub const KV: usize = 4;
pub const WIDTH: usize = 256;
pub const SCALE: f32 = 0.0625;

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

    fn signed(&mut self) -> f32 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (u * 2.0 - 1.0) as f32
    }
}

/// Why a fixture computation refused (qsa_attn_contract.zig:71).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QsaStressRequiresEqualScores,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("QsaStressRequiresEqualScores")
    }
}

impl std::error::Error for Error {}

/// The attention fixture: the bf16 query, key and value tables, the selected
/// ids and the per-row counts (qsa_attn_contract.zig:11).
pub struct Fixture {
    pub rows: usize,
    pub keys: usize,
    pub capacity: usize,
    pub sparse: bool,
    pub stress: bool,
    pub query: Vec<u16>,
    pub key: Vec<u16>,
    pub value: Vec<u16>,
    pub ids: Vec<i32>,
    pub nk: Vec<i32>,
    pub spr: Vec<i32>,
}

impl Fixture {
    /// The fixture over `shape`, filled by `fill`
    /// (qsa_attn_contract.zig:23 make).
    pub fn make(shape: Shape, fill: rows::Fill, seed: u64) -> Fixture {
        let capacity = shape.k * if shape.n == 2 { 2 } else { 1 };
        let mut f = Fixture {
            rows: shape.rows,
            keys: shape.k,
            capacity,
            sparse: shape.n == 2,
            stress: fill == rows::Fill::Stress,
            query: vec![0; shape.rows * HEADS * WIDTH],
            key: vec![0; capacity * KV * WIDTH],
            value: vec![0; capacity * KV * WIDTH],
            ids: vec![0; shape.rows * shape.k],
            nk: vec![shape.k as i32; shape.rows],
            spr: vec![i32::from(shape.n == 2); shape.rows],
        };
        let mut rng = SplitMix64(seed);
        for v in &mut f.query {
            *v = contract::to_bf16(if f.stress { 0.0 } else { rng.signed() });
        }
        for v in &mut f.key {
            *v = contract::to_bf16(if f.stress { 0.0 } else { rng.signed() });
        }
        let half = f.keys / 2;
        for j in 0..f.capacity {
            for h in 0..KV {
                for d in 0..WIDTH {
                    let ordinal = if f.sparse { j / 2 } else { j };
                    let at = if ordinal < half {
                        ordinal
                    } else {
                        ordinal - half
                    };
                    let positive: f32 = if at % 2 == 0 { 127.0 } else { 16256.0 };
                    let residual: f32 = if at < 8 && at % 2 == 0 { 1.0 } else { 0.0 };
                    let stress_value = if ordinal < half {
                        positive
                    } else if ordinal < 2 * half {
                        residual - positive
                    } else {
                        0.0
                    };
                    let v = if f.sparse && j % 2 == 0 {
                        32.0
                    } else if f.stress {
                        stress_value
                    } else {
                        rng.signed()
                    };
                    f.value[(j * KV + h) * WIDTH + d] = if fill == rows::Fill::Nonfinite && d < 3 {
                        [0x7fc0u16, 0x7f80, 0xff80][d]
                    } else {
                        contract::to_bf16(v)
                    };
                }
            }
        }
        for r in 0..f.rows {
            for j in 0..f.keys {
                f.ids[r * f.keys + j] = (2 * (f.keys - 1 - j) + 1) as i32;
            }
        }
        f
    }

    /// The independent binary64 attention into `want` and its tolerance
    /// (qsa_attn_contract.zig:46 evaluate).
    pub fn evaluate(&self, want: &mut [f64], tolerance: &mut [f64]) {
        for r in 0..self.rows {
            for h in 0..HEADS {
                let kh = h / (HEADS / KV);
                let q: Vec<f64> = (0..WIDTH)
                    .map(|d| {
                        f64::from(contract::from_bf16(self.query[(r * HEADS + h) * WIDTH + d]))
                    })
                    .collect();
                let mut k = vec![0f64; self.keys * WIDTH];
                let mut v = vec![0f64; k.len()];
                let mut ids = vec![0usize; self.keys];
                for j in 0..self.keys {
                    ids[j] = j;
                    let source: usize = if self.sparse {
                        self.ids[r * self.keys + j] as usize
                    } else {
                        j
                    };
                    for d in 0..WIDTH {
                        k[j * WIDTH + d] = f64::from(contract::from_bf16(
                            self.key[(source * KV + kh) * WIDTH + d],
                        ));
                        v[j * WIDTH + d] = f64::from(contract::from_bf16(
                            self.value[(source * KV + kh) * WIDTH + d],
                        ));
                    }
                }
                let at = (r * HEADS + h) * WIDTH;
                attention_ref::head(
                    &q,
                    &k,
                    &v,
                    &ids,
                    WIDTH,
                    f64::from(SCALE),
                    &mut want[at..][..WIDTH],
                    &mut tolerance[at..][..WIDTH],
                );
            }
        }
    }

    /// The equal-score simulation: every value term summed at the accumulator
    /// and order over the equal terms' count (qsa_attn_contract.zig:70
    /// simulate).
    ///
    /// # Errors
    /// [`Error::QsaStressRequiresEqualScores`] when the fixture is not the
    /// stress fill (its scores are not equal).
    pub fn simulate(&self, acc: Accum, order: rows::Order, out: &mut [f64]) -> Result<(), Error> {
        if !self.stress {
            return Err(Error::QsaStressRequiresEqualScores);
        }
        let ones = vec![1f64; self.keys];
        let l = rows::sum_in(acc, order, &ones);
        for r in 0..self.rows {
            for h in 0..HEADS {
                for d in 0..WIDTH {
                    let terms: Vec<f64> = (0..self.keys)
                        .map(|j| {
                            let key: usize = if self.sparse {
                                self.ids[r * self.keys + j] as usize
                            } else {
                                j
                            };
                            f64::from(contract::from_bf16(
                                self.value[(key * KV + h / (HEADS / KV)) * WIDTH + d],
                            ))
                        })
                        .collect();
                    out[(r * HEADS + h) * WIDTH + d] = rows::sum_in(acc, order, &terms) / l;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The evaluated attention is finite and its tolerance non-negative at
    /// every served slot (qsa_attn_contract.zig:46).
    #[test]
    fn the_evaluation_fills_every_served_slot() {
        let shape = Shape {
            rows: 1,
            n: 1,
            k: 8,
        };
        let f = Fixture::make(shape, rows::Fill::Random, 4);
        assert_eq!(f.capacity, 8);
        assert!(!f.sparse);
        let mut want = vec![0f64; shape.rows * HEADS * WIDTH];
        let mut tolerance = vec![0f64; want.len()];
        f.evaluate(&mut want, &mut tolerance);
        assert!(want.iter().all(|v| v.is_finite()));
        assert!(tolerance.iter().all(|t| *t >= 0.0));
    }

    /// The simulation refuses a non-stress fixture and averages the values
    /// under equal scores (qsa_attn_contract.zig:70).
    #[test]
    fn the_simulation_averages_the_equal_score_terms() {
        let shape = Shape {
            rows: 1,
            n: 1,
            k: 8,
        };
        let mut out = vec![0f64; shape.rows * HEADS * WIDTH];
        let random = Fixture::make(shape, rows::Fill::Random, 4);
        assert_eq!(
            random.simulate(Accum::None, rows::Order::Sequential, &mut out),
            Err(Error::QsaStressRequiresEqualScores)
        );
        let stress = Fixture::make(shape, rows::Fill::Stress, 4);
        stress
            .simulate(Accum::None, rows::Order::Sequential, &mut out)
            .unwrap();
        // every score is equal, so each output is the mean of its value column
        let (r, h, d) = (0, 0, 5);
        let mean: f64 = (0..stress.keys)
            .map(|j| {
                f64::from(contract::from_bf16(
                    stress.value[(j * KV + h / (HEADS / KV)) * WIDTH + d],
                ))
            })
            .sum::<f64>()
            / stress.keys as f64;
        assert_eq!(out[(r * HEADS + h) * WIDTH + d], mean);
    }
}
