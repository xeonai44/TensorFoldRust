//! The cluster's exact reductions: a fixed binary tree over S slices,
//! with any contiguous split of the slices over ranks.
//!
//! Port of `zig/src/cluster/canon.zig` (165 lines). Every split gives
//! the same bits — the tree's order fixes the float addition — where a
//! plain left-to-right sum does not.

/// Slices [begin, end) of a reduction (heads, intermediate columns,
/// expert groups) (upstream canon.zig:5 Range — the zeroed default as
/// `Default`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub begin: u32,
    pub end: u32,
}

impl Range {
    pub fn len(&self) -> u32 {
        self.end - self.begin
    }

    pub fn is_empty(&self) -> bool {
        self.end == self.begin
    }
}

/// Split `units` over ranks in proportion to `weights`: largest
/// remainder, ties to the lower rank, contiguous in rank order (upstream
/// canon.zig:15 partition — the 256-rank ceiling as the arrays' bound).
pub fn partition(units: u32, weights: &[u64], out: &mut [Range]) {
    assert!(out.len() == weights.len() && weights.len() <= 256);
    let mut total: u128 = 0;
    for w in weights {
        total += *w as u128;
    }
    let mut share = [0u32; 256];
    let mut rest = [0u128; 256];
    let mut given = 0u32;
    for (i, w) in weights.iter().enumerate() {
        if total == 0 {
            break;
        }
        let exact = units as u128 * *w as u128;
        share[i] = (exact / total) as u32;
        rest[i] = exact % total;
        given += share[i];
    }
    while given < units {
        let mut best = 0usize;
        for i in 0..weights.len() {
            if total == 0
                || rest[i] > rest[best]
                || (rest[best] == 0 && weights[best] == 0 && weights[i] > 0)
            {
                best = i;
            }
        }
        share[best] += 1;
        rest[best] = 0;
        given += 1;
    }
    let mut at = 0u32;
    for (i, r) in out.iter_mut().enumerate() {
        *r = Range {
            begin: at,
            end: at + share[i],
        };
        at += share[i];
    }
}

/// The largest power of two not past `x` (upstream's floorPowerOfTwo).
fn floor_pow2(x: u32) -> u32 {
    if x.is_power_of_two() {
        x
    } else {
        x.next_power_of_two() / 2
    }
}

/// The maximal aligned dyadic intervals that cover `r` exactly, smallest
/// offset first (upstream canon.zig:45 cover).
pub fn cover(r: Range, out: &mut [Range]) -> usize {
    let mut n = 0usize;
    let mut at = r.begin;
    while at < r.end {
        let mut size = floor_pow2(r.end - at);
        if at != 0 {
            size = size.min(1u32 << at.trailing_zeros());
        }
        out[n] = Range {
            begin: at,
            end: at + size,
        };
        n += 1;
        at += size;
    }
    n
}

/// One aligned interval's partial sum: what a rank sends for the slices
/// it owns (upstream canon.zig:59 Part).
#[derive(Clone, Copy, Debug)]
pub struct Part<'a> {
    pub range: Range,
    pub data: &'a [f32],
}

/// Whether `parts` tile [0, units) with aligned power-of-two intervals that
/// never overlap: all `reduce` can evaluate (upstream canon.zig:62 tiles).
#[must_use]
pub fn tiles(units: u32, parts: &[Part]) -> bool {
    let mut covered: u64 = 0;
    for (i, p) in parts.iter().enumerate() {
        let r = p.range;
        if r.begin >= r.end || r.end > units {
            return false;
        }
        let size = r.end - r.begin;
        if !size.is_power_of_two() || r.begin % size != 0 {
            return false;
        }
        for q in &parts[..i] {
            if r.begin < q.range.end && q.range.begin < r.end {
                return false;
            }
        }
        covered += u64::from(size);
    }
    covered == u64::from(units)
}

/// Element `i` of the tree over [lo, hi): a part that is exactly this
/// interval, else left half + right half (upstream canon.zig:62 eval).
fn eval(parts: &[Part], lo: u32, hi: u32, i: usize) -> f32 {
    for p in parts {
        if p.range.begin == lo && p.range.end == hi {
            return p.data[i];
        }
    }
    let mid = lo + (hi - lo) / 2;
    assert!(hi - lo > 1);
    eval(parts, lo, mid, i) + eval(parts, mid, hi, i)
}

/// The root of the tree over [0, units) from parts that tile it with
/// aligned intervals; units is a power of two (upstream canon.zig:70
/// reduce).
pub fn reduce(units: u32, parts: &[Part], out: &mut [f32]) {
    assert!(units.is_power_of_two());
    for (i, o) in out.iter_mut().enumerate() {
        *o = eval(parts, 0, units, i);
    }
}

/// Element `i` of aligned interval [lo, hi) from single slices
/// (slices`[k]` is slice base + k), summed in the tree's order (upstream
/// canon.zig:76 subtree).
pub fn subtree(slices: &[&[f32]], base: u32, lo: u32, hi: u32, i: usize) -> f32 {
    if hi - lo == 1 {
        return slices[(lo - base) as usize][i];
    }
    let mid = lo + (hi - lo) / 2;
    subtree(slices, base, lo, mid, i) + subtree(slices, base, mid, hi, i)
}

/// A rank's parts from its own slice partials (`slices[k]` is slice
/// r.begin + k): each covering interval in tree order (upstream
/// canon.zig:83 local — the Parts borrow the scratch, upstream's arena
/// slices).
pub fn local<'a>(
    r: Range,
    slices: &[&'a [f32]],
    scratch: &'a mut [f32],
    out: &mut [Part<'a>],
) -> usize {
    let mut ranges = [Range::default(); 32];
    let n = cover(r, &mut ranges);
    let width = if slices.is_empty() { 0 } else { slices[0].len() };
    let mut rest: &'a mut [f32] = scratch;
    for (k, c) in ranges[..n].iter().enumerate() {
        // the scratch splits into the covering intervals' buffers
        let (dst, tail) = rest.split_at_mut(width);
        rest = tail;
        for (i, d) in dst.iter_mut().enumerate() {
            *d = subtree(slices, r.begin, c.begin, c.end, i);
        }
        out[k] = Part {
            range: *c,
            data: dst,
        };
    }
    n
}

/// Which rank owns slice `s` under `ranges` (upstream canon.zig:96
/// owner — the caller guarantees the slice is owned).
pub fn owner(ranges: &[Range], s: u32) -> usize {
    for (i, r) in ranges.iter().enumerate() {
        if s >= r.begin && s < r.end {
            return i;
        }
    }
    panic!("slice {s} is owned by nobody")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_follow_the_weights_stay_contiguous_and_cover_every_slice() {
        // upstream canon.zig:101's test
        let mut r = [Range::default(); 4];
        partition(8, &[1, 1, 1, 1], &mut r);
        for (i, x) in r.iter().enumerate() {
            assert_eq!(
                *x,
                Range {
                    begin: (2 * i) as u32,
                    end: (2 * i + 2) as u32
                }
            );
        }
        partition(8, &[2, 1, 1, 0], &mut r);
        assert_eq!(r[0].len(), 4);
        assert_eq!(r[3].len(), 0);
        assert_eq!(r[3].end, 8);
        let mut three = [Range::default(); 3];
        partition(8, &[1, 1, 1], &mut three);
        assert_eq!(three[0].len(), 3);
        assert_eq!(three[1].len(), 3);
        assert_eq!(three[2].len(), 2);
        let mut many = [Range::default(); 16];
        partition(8, &[5; 16], &mut many);
        let total: u32 = many.iter().map(|x| x.len()).sum();
        assert_eq!(total, 8);
    }

    #[test]
    fn covers_are_maximal_aligned_intervals() {
        // upstream canon.zig:121's test
        let mut c = [Range::default(); 8];
        assert_eq!(
            cover(
                Range {
                    begin: 0,
                    end: 8
                },
                &mut c
            ),
            1
        );
        assert_eq!(
            cover(
                Range {
                    begin: 2,
                    end: 5
                },
                &mut c
            ),
            2
        );
        assert_eq!(
            c[0],
            Range {
                begin: 2,
                end: 4
            }
        );
        assert_eq!(
            c[1],
            Range {
                begin: 4,
                end: 5
            }
        );
        assert_eq!(
            cover(
                Range {
                    begin: 3,
                    end: 6
                },
                &mut c
            ),
            2
        );
        assert_eq!(
            c[1],
            Range {
                begin: 4,
                end: 6
            }
        );
        assert_eq!(
            cover(
                Range {
                    begin: 5,
                    end: 5
                },
                &mut c
            ),
            0
        );
    }

    #[test]
    fn every_split_of_the_slices_over_any_number_of_ranks_gives_the_same_bits() {
        // upstream canon.zig:132's test — the exactness contract: every
        // split gives the same bits, a plain left-to-right sum does not
        const UNITS: usize = 8;
        const WIDTH: usize = 64;
        // the prng's stand-in: a splitmix64 walk over [0, 1)
        let mut state: u64 = 11;
        let mut next = move || {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f32 / (1u64 << 53) as f64 as f32
        };
        let mut slices = [[0f32; WIDTH]; UNITS];
        for s in &mut slices {
            for v in s.iter_mut() {
                let scale = ((next() * 1e6) as i64 % 12) - 3;
                *v = (next() - 0.5) * 10f32.powi(scale as i32);
            }
        }
        let splits: [&[u64]; 7] = [
            &[1],
            &[1, 1],
            &[1, 1, 1],
            &[1, 1, 1, 1],
            &[5, 1, 2],
            &[1, 1, 1, 1, 1, 1, 1, 1],
            &[0, 3, 0, 1],
        ];
        let mut want = [0f32; WIDTH];
        for (wi, weights) in splits.iter().enumerate() {
            let mut ranges = [Range::default(); 8];
            partition(UNITS as u32, weights, &mut ranges[..weights.len()]);
            let mut parts_vec: Vec<Part> = Vec::new();
            let mut scratch = vec![0f32; weights.len() * 4 * WIDTH];
            let mut rest: &mut [f32] = &mut scratch;
            for r in ranges[..weights.len()].iter() {
                let mine: Vec<&[f32]> =
                    slices[r.begin as usize..r.end as usize].iter().map(|s| s.as_slice()).collect();
                let mut parts = [Part {
                    range: Range::default(),
                    data: &[],
                }; 32];
                let (row, tail) = rest.split_at_mut(4 * WIDTH);
                rest = tail;
                let np = local(
                    *r,
                    &mine,
                    row,
                    &mut parts[..],
                );
                parts_vec.extend_from_slice(&parts[..np]);
            }
            let mut got = [0f32; WIDTH];
            reduce(UNITS as u32, &parts_vec, &mut got);
            if wi == 0 {
                want = got;
            }
            assert_eq!(
                want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
            );
        }
        // a plain left-to-right sum gives different bits somewhere
        let mut differs = false;
        for i in 0..WIDTH {
            let mut naive = 0f32;
            for s in &slices {
                naive += s[i];
            }
            differs = differs || naive.to_bits() != want[i].to_bits();
        }
        assert!(differs);
    }

    /// Upstream: `canon.zig:181  test "canon tiles: a rank split's covers tile the units; a gap, overlap, misaligned or outside interval does not"`.
    #[test]
    fn canon_tiles_a_rank_splits_covers_tile_the_units_a_gap_overlap_misaligned_or_outside_interval_does_not()
    {
        let d: &[f32] = &[];
        let mut covers = [Range::default(); 32];
        let mut parts = [Part { range: Range::default(), data: d }; 64];
        let mut n = 0usize;
        for r in [
            Range { begin: 0, end: 3 },
            Range { begin: 3, end: 8 },
        ] {
            let cn = cover(r, &mut covers);
            for c in &covers[..cn] {
                parts[n] = Part {
                    range: *c,
                    data: d,
                };
                n += 1;
            }
        }
        assert!(tiles(8, &parts[..n]));
        let bad: [&[Range]; 5] = [
            &[Range { begin: 0, end: 4 }, Range { begin: 4, end: 6 }],
            &[
                Range { begin: 0, end: 4 },
                Range { begin: 2, end: 4 },
                Range { begin: 4, end: 8 },
            ],
            &[
                Range { begin: 0, end: 2 },
                Range { begin: 2, end: 6 },
                Range { begin: 6, end: 8 },
            ],
            &[Range { begin: 0, end: 8 }, Range { begin: 8, end: 16 }],
            &[Range { begin: 0, end: 8 }, Range { begin: 5, end: 5 }],
        ];
        for rs in bad {
            for (r, p) in rs.iter().zip(parts.iter_mut()) {
                *p = Part { range: *r, data: d };
            }
            assert!(!tiles(8, &parts[..rs.len()]));
        }
        parts[0] = Part {
            range: Range { begin: 0, end: 3 },
            data: d,
        };
        parts[1] = Part {
            range: Range { begin: 3, end: 4 },
            data: d,
        };
        assert!(!tiles(4, &parts[..2]));
    }
}
