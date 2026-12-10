//! Independent numeric total-order sorting checks QSA membership, stable
//! block emission and untouched padding.
//!
//! Port of `zig/src/families/qwen4/qsa_select_contract.zig`'s fixture half
//! (the `Case` kernel and backend rig are the device half). The fixture's
//! random values use the port's SplitMix64, not Zig's `DefaultPrng`.

use std::cmp::Ordering;
use tensorfold_core::contract::{Shape, rows::Fill};

/// The tokens a row selects and the keys a block holds
/// (qsa_select_contract.zig:6-8).
pub const TOP: usize = 128;
pub const RATIO: usize = 8;
pub const IDW: usize = (TOP + 1) * RATIO;

/// The signed NaN payloads and zeros the total order distinguishes
/// (qsa_select_contract.zig:9).
pub const SPECIAL: [u32; 9] = [
    0xffc00007, 0xff800001, 0xff800000, 0x80000000, 0x00000000, 0x7f800000, 0x7f800001, 0x7fc00001,
    0x7fc00007,
];

#[derive(Clone, Copy, Debug)]
struct Entry {
    score: f32,
    index: usize,
}

/// The numeric total order: score descending, NaNs by sign then payload (a
/// positive NaN never precedes a number), zeros by sign, and the earlier block
/// on a tie (qsa_select_contract.zig:11 before).
fn before(a: Entry, b: Entry) -> bool {
    let an = a.score.is_nan();
    let bn = b.score.is_nan();
    let ab = a.score.to_bits();
    let bb = b.score.to_bits();
    let negative_a = a.score.is_sign_negative();
    let negative_b = b.score.is_sign_negative();
    if an || bn {
        if an && bn {
            if negative_a != negative_b {
                return !negative_a;
            }
            let ap = ab & 0x7fffff;
            let bp = bb & 0x7fffff;
            if ap != bp {
                return if negative_a { ap < bp } else { ap > bp };
            }
        } else {
            return if an { !negative_a } else { negative_b };
        }
    } else {
        if a.score != b.score {
            return a.score > b.score;
        }
        if negative_a != negative_b {
            return !negative_a;
        }
    }
    a.index < b.index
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
}

/// The selection fixture: the scores, the block ends and completeness, and
/// the expected selected ids (-1 past what a row emits)
/// (qsa_select_contract.zig:31).
pub struct Fixture {
    pub rows: usize,
    pub stride: usize,
    pub scores: Vec<f32>,
    pub complete: Vec<i32>,
    pub ends: Vec<i32>,
    pub want: Vec<i32>,
}

impl Fixture {
    /// The fixture over `shape`, filled by `fill`
    /// (qsa_select_contract.zig:38 make).
    pub fn make(shape: Shape, fill: Fill, seed: u64) -> Fixture {
        let end = shape.n * RATIO + shape.k - 1;
        let stride = (end + shape.rows - 1) / RATIO + 7;
        let mut f = Fixture {
            rows: shape.rows,
            stride,
            scores: vec![0.0; shape.rows * stride],
            complete: vec![0; shape.rows],
            ends: vec![0; shape.rows],
            want: vec![-1; shape.rows * IDW],
        };
        let mut rng = SplitMix64(seed);
        let mut entries = vec![
            Entry {
                score: 0.0,
                index: 0
            };
            stride
        ];
        let mut chosen = vec![false; stride];
        for r in 0..shape.rows {
            let live = end + r;
            let blocks = live / RATIO;
            f.ends[r] = live as i32;
            f.complete[r] = blocks as i32;
            for b in 0..stride {
                f.scores[r * stride + b] = if b >= blocks {
                    f32::from_bits(0x7fff_ffff)
                } else if fill == Fill::Stress {
                    0.0
                } else if fill == Fill::Nonfinite {
                    match r % 4 {
                        0 => 0.0,
                        1 => f32::from_bits(0x7fc0_0000 + (b % 1024) as u32 + 1),
                        2 => f32::from_bits(0xffc0_0000 + (b % 1024) as u32 + 1),
                        _ => {
                            if b % 2 == 0 {
                                0.0
                            } else {
                                -0.0
                            }
                        }
                    }
                } else {
                    ((rng.next() % 33) as i32 - 16) as f32
                };
            }
            if fill == Fill::Nonfinite {
                for (b, bits) in SPECIAL.iter().enumerate() {
                    if b < blocks {
                        f.scores[r * stride + b] = f32::from_bits(*bits);
                    }
                }
            }
            if blocks <= TOP {
                continue;
            }
            for (b, entry) in entries[..blocks].iter_mut().enumerate() {
                *entry = Entry {
                    score: f.scores[r * stride + b],
                    index: b,
                };
            }
            entries[..blocks].sort_by(|a, b| {
                if before(*a, *b) {
                    Ordering::Less
                } else if before(*b, *a) {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            });
            chosen.fill(false);
            for entry in &entries[..TOP] {
                chosen[entry.index] = true;
            }
            let mut at = r * IDW;
            for (b, yes) in chosen[..blocks].iter().enumerate() {
                if *yes {
                    for j in 0..RATIO {
                        f.want[at] = (b * RATIO + j) as i32;
                        at += 1;
                    }
                }
            }
            for token in blocks * RATIO..live {
                f.want[at] = token as i32;
                at += 1;
            }
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(score: f32, index: usize) -> Entry {
        Entry { score, index }
    }

    /// The total order: descending scores, signed zeros, NaNs by sign and
    /// payload (a positive NaN after a number), the earlier block on a tie
    /// (qsa_select_contract.zig:11).
    #[test]
    fn the_total_order_reads_signs_payloads_and_indices() {
        // a larger score comes first
        assert!(before(entry(2.0, 5), entry(1.0, 0)));
        // a tie goes to the earlier block
        assert!(before(entry(1.0, 0), entry(1.0, 1)));
        // +0 before -0
        assert!(before(entry(0.0, 9), entry(-0.0, 0)));
        // a positive NaN precedes a negative one and a number (upstream's
        // total order), and a number never precedes the positive NaN
        let neg_nan = f32::from_bits(0xffc0_0000);
        let pos_nan = f32::from_bits(0x7fc0_0000);
        assert!(before(entry(pos_nan, 0), entry(neg_nan, 9)));
        assert!(!before(entry(neg_nan, 9), entry(pos_nan, 0)));
        assert!(before(entry(pos_nan, 0), entry(1.0, 9)));
        assert!(!before(entry(1.0, 9), entry(pos_nan, 0)));
        // a larger positive payload first, a larger negative one last
        assert!(before(
            entry(f32::from_bits(0x7fc0_0002), 1),
            entry(f32::from_bits(0x7fc0_0001), 0)
        ));
        assert!(before(
            entry(f32::from_bits(0xffc0_0001), 1),
            entry(f32::from_bits(0xffc0_0002), 0)
        ));
    }

    /// A row with more blocks than the selection keeps emits the chosen blocks
    /// in order and then the incomplete tail; a short row emits nothing
    /// (qsa_select_contract.zig:38).
    #[test]
    fn the_fixture_emits_the_chosen_blocks_and_the_tail() {
        let shape = Shape {
            rows: 1,
            n: 1024,
            k: 128,
        };
        let f = Fixture::make(shape, Fill::Random, 9);
        assert_eq!(f.ends[0], 1024 * 8 + 128 - 1);
        assert_eq!(f.complete[0], (1024 * 8 + 128 - 1) / 8);
        // the top-128 blocks (8 ids each) and the seven-token tail
        let emitted = f.want.iter().filter(|v| **v >= 0).count();
        assert_eq!(emitted, 128 * 8 + 7);
        // the tail is the live tokens after the last whole block
        let blocks = f.complete[0] as usize;
        let live = f.ends[0] as usize;
        let tail: Vec<i32> = f.want[128 * 8..emitted].to_vec();
        assert_eq!(
            tail,
            (blocks * 8..live).map(|t| t as i32).collect::<Vec<_>>()
        );
        // a short row has nothing to select: its want stays untouched
        let short = Fixture::make(
            Shape {
                rows: 1,
                n: 8,
                k: 8,
            },
            Fill::Random,
            9,
        );
        assert!(short.want.iter().all(|v| *v == -1));
    }
}
