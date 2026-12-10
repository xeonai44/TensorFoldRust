//! QSA scores have an independent f64 dot, IEEE max-number ReLU and
//! exact-integer accumulator stress.
//!
//! Port of `zig/src/families/qwen4/qsa_scores_contract.zig`'s fixture half
//! (its `Case` kernel and backend rig are the device half). The fixture's
//! random values use the port's SplitMix64, not Zig's `DefaultPrng`.

use tensorfold_core::contract::{self, rows, Accum};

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

/// The scores fixture: rows of four query heads over 128 dims and the pooled
/// keys of `blocks` blocks (qsa_scores_contract.zig:6 Fixture).
pub struct Fixture {
    pub rows: usize,
    pub blocks: usize,
    pub query: Vec<u16>,
    pub pooled: Vec<u16>,
    pub complete: Vec<i32>,
}

impl Fixture {
    /// The fixture over `rows` rows and `blocks` blocks, filled by `fill`
    /// (qsa_scores_contract.zig:12 make).
    pub fn make(rows: usize, blocks: usize, fill: rows::Fill, seed: u64) -> Fixture {
        let query_len = rows * 4 * 128;
        let pooled_len = blocks * 128;
        let mut rng = SplitMix64(seed);
        let query: Vec<u16> = (0..query_len)
            .map(|i| {
                contract::to_bf16(match fill {
                    rows::Fill::Nonfinite => 1.0,
                    rows::Fill::Stress => {
                        if i % 128 < 64 {
                            127.0
                        } else {
                            126.0
                        }
                    }
                    rows::Fill::Random => rng.signed(),
                })
            })
            .collect();
        let mut pooled: Vec<u16> = (0..pooled_len)
            .map(|i| {
                contract::to_bf16(match fill {
                    rows::Fill::Nonfinite => 1.0,
                    rows::Fill::Stress => {
                        if i % 128 < 64 {
                            127.0
                        } else {
                            -128.0
                        }
                    }
                    rows::Fill::Random => rng.signed(),
                })
            })
            .collect();
        if fill == rows::Fill::Nonfinite {
            for (i, v) in [0x7fc0u16, 0x7f80, 0xff80].into_iter().enumerate() {
                pooled[i * 128] = v;
            }
        }
        Fixture {
            rows,
            blocks,
            query,
            pooled,
            complete: vec![blocks as i32; rows],
        }
    }

    /// The independent f64 scores and their magnitudes
    /// (qsa_scores_contract.zig:23 reference).
    pub fn reference(&self, want: &mut [f64], mag: &mut [f64], acc: Accum, order: rows::Order) {
        for r in 0..self.rows {
            for b in 0..self.blocks {
                let mut heads = [0f64; 4];
                let mut magnitude: f64 = 0.0;
                for (h, head) in heads.iter_mut().enumerate() {
                    let mut terms = [0f64; 128];
                    for (d, term) in terms.iter_mut().enumerate() {
                        *term = f64::from(contract::from_bf16(self.query[(r * 4 + h) * 128 + d]))
                            * f64::from(contract::from_bf16(self.pooled[b * 128 + d]));
                        magnitude += term.abs();
                    }
                    let dot = rows::sum_in(acc, order, &terms);
                    *head = if dot.is_nan() { 0.0 } else { dot.max(0.0) };
                }
                let at = r * self.blocks + b;
                want[at] = rows::sum_in(acc, order, &heads) / 128f64.sqrt();
                mag[at] = magnitude / 128f64.sqrt();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exact-integer stress proves the F32 sums: the reduced orders agree
    /// in F32, while F16 and BF16 accumulators lose them.
    #[test]
    fn integer_stress_proves_exact_f32_sums_and_separates_every_reduced_order() {
        let f = Fixture::make(1, 129, rows::Fill::Stress, 0x367);
        let mut want = [0f64; 129];
        let mut mag = [0f64; 129];
        f.reference(&mut want, &mut mag, Accum::None, rows::Order::Sequential);
        for order in [
            rows::Order::Sequential,
            rows::Order::Pairwise,
            rows::Order::Strided,
        ] {
            let mut out = [0f64; 129];
            f.reference(&mut out, &mut mag, Accum::F32, order);
            assert_eq!(out, want, "{order:?}");
            for acc in [Accum::F16, Accum::Bf16] {
                f.reference(&mut out, &mut mag, acc, order);
                for (got, v) in out.iter().zip(&want) {
                    assert!(
                        !got.is_finite()
                            || (got - v).abs() > 1000.0 * contract::unit(Accum::F32) * v.abs(),
                        "{acc:?} {order:?}: {got} vs {v}"
                    );
                }
            }
        }
    }

    /// The non-finite fill plants the pooled sentinels, and the random one is
    /// finite.
    #[test]
    fn the_fixture_fill_reaches_the_sentinels() {
        let f = Fixture::make(1, 3, rows::Fill::Nonfinite, 1);
        assert_eq!(f.pooled[0], 0x7fc0);
        assert_eq!(f.pooled[128], 0x7f80);
        assert_eq!(f.pooled[256], 0xff80);
        let g = Fixture::make(1, 2, rows::Fill::Random, 2);
        assert!(g.query.iter().all(|v| (v & 0x7f80) != 0x7f80));
    }
}
