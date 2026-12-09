//! Lane packs: words tiled, scale pairs group-major, and one run per bit
//! width when a fused stack mixes widths.
//!
//! Port of `zig/src/families/flashnext/pack_lane.zig`'s pure half: the word
//! permutation, the run grouping and the tiling rule. The `Q` tensor handles,
//! the scale pairing and the pack writer wait on the replay surface's
//! formatted loads and the pack output shape.

use crate::affine;

/// One bit width's members, in member order, at their smallest group: one
/// product, as decode.py's `_stacked` (pack_lane.zig:87 Run).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub bits: u8,
    pub group: usize,
    pub members: u16,
    pub rows: usize,
}

/// The run grouping's refusals (pack_lane.zig:90-100).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunError {
    EmptyLaneStack,
    TooManyLaneMembers,
    TooManyLaneRuns,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RunError::EmptyLaneStack => "EmptyLaneStack",
            RunError::TooManyLaneMembers => "TooManyLaneMembers",
            RunError::TooManyLaneRuns => "TooManyLaneRuns",
        })
    }
}

impl std::error::Error for RunError {}

/// The lane pipeline's word permutation: rows tiled `nt` at a time, a group's
/// words innermost (pack_lane.zig:31 tileWeight). Upstream aliases `flat` as
/// `u32`; the port reads and writes native-endian words, so the result is the
/// same permutation.
///
/// # Panics
/// When `flat` is not whole words or `rows` does not fill `nt` tiles.
pub fn tile_weight(flat: &[u8], rows: usize, kw: usize, nt: usize, w: usize) -> Vec<u8> {
    assert!(flat.len() % 4 == 0, "a weight is whole u32 words");
    assert!(nt > 0 && rows % nt == 0, "rows fill whole tiles");
    let words: Vec<u32> = flat
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().expect("4 bytes")))
        .collect();
    let mut out = vec![0u32; words.len()];
    let groups = kw / w;
    for t in 0..rows / nt {
        for g in 0..groups {
            for j in 0..nt {
                for c in 0..w {
                    out[((t * groups + g) * nt + j) * w + c] = words[(t * nt + j) * kw + g * w + c];
                }
            }
        }
    }
    out.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

/// Runs by bit width in first-seen order, adjacent or not, so `split_k(N, K)`
/// sees 0.6.6's N; group 128 reads as 64 (pack_lane.zig:90 runsOf).
///
/// # Errors
/// [`RunError::EmptyLaneStack`] for no members or a row/spec mismatch,
/// [`RunError::TooManyLaneMembers`] past 16, and
/// [`RunError::TooManyLaneRuns`] when `out` cannot hold the runs.
pub fn runs_of<'a>(
    specs: &[affine::Spec],
    rows: &[usize],
    out: &'a mut [Run],
) -> Result<&'a [Run], RunError> {
    if specs.is_empty() || specs.len() != rows.len() {
        return Err(RunError::EmptyLaneStack);
    }
    if specs.len() > 16 {
        return Err(RunError::TooManyLaneMembers);
    }
    let mut n = 0;
    for (i, (spec, row_count)) in specs.iter().zip(rows).enumerate() {
        let bit = 1u16 << i;
        let mut placed = false;
        for run in &mut out[..n] {
            if run.bits != spec.bits {
                continue;
            }
            run.members |= bit;
            run.rows += row_count;
            run.group = run.group.min(spec.group);
            placed = true;
            break;
        }
        if !placed {
            if n == out.len() {
                return Err(RunError::TooManyLaneRuns);
            }
            out[n] = Run {
                bits: spec.bits,
                group: spec.group,
                members: bit,
                rows: *row_count,
            };
            n += 1;
        }
    }
    for run in &mut out[..n] {
        run.group = run.group.min(64);
    }
    Ok(&out[..n])
}

/// Whether a run of `rows` columns is tiled: 32 at a time when they divide,
/// else MLX's layout (pack_lane.zig:113 tiled).
pub fn tiled(rows: usize) -> bool {
    rows % 32 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(bits: u8, group: usize) -> affine::Spec {
        affine::Spec::init(bits as usize, group).unwrap()
    }

    fn expect_runs(specs: &[affine::Spec], rows: &[usize], want: &[Run]) {
        let mut buf = [Run::default(); 8];
        let runs = runs_of(specs, &rows[..specs.len()], &mut buf).unwrap();
        assert_eq!(runs, want);
    }

    // row counts of q, k, v and index_qk
    const ATT: [usize; 4] = [12288, 512, 512, 640];
    // row counts of in_proj_qkv, z, b and a
    const GDN: [usize; 4] = [10240, 6144, 48, 48];

    /// Upstream's first walk (pack_lane_test.zig:22): members of equal bits
    /// form one run at their smallest group, in first-seen order.
    #[test]
    fn members_of_equal_bits_form_one_run_at_their_smallest_group() {
        // an 8-bit v between 6-bit q, k and index_qk; q, k and index_qk are
        // one product
        expect_runs(
            &[spec(6, 64), spec(6, 64), spec(8, 64), spec(6, 64)],
            &ATT,
            &[
                Run {
                    bits: 6,
                    group: 64,
                    members: 0b1011,
                    rows: 12288 + 512 + 640,
                },
                Run {
                    bits: 8,
                    group: 64,
                    members: 0b0100,
                    rows: 512,
                },
            ],
        );
        // a 6/128 v among 6/64 members is regrouped into the one 6/64 product
        expect_runs(
            &[spec(6, 64), spec(6, 64), spec(6, 128), spec(6, 64)],
            &ATT,
            &[Run {
                bits: 6,
                group: 64,
                members: 0b1111,
                rows: 13952,
            }],
        );
        // GDN inputs: qkv 4/64, z and b 5/128, a 6/64; the 5-bit run is read
        // in groups of 64 on the lane
        expect_runs(
            &[spec(4, 64), spec(5, 128), spec(5, 128), spec(6, 64)],
            &GDN,
            &[
                Run {
                    bits: 4,
                    group: 64,
                    members: 0b0001,
                    rows: 10240,
                },
                Run {
                    bits: 5,
                    group: 64,
                    members: 0b0110,
                    rows: 6192,
                },
                Run {
                    bits: 6,
                    group: 64,
                    members: 0b1000,
                    rows: 48,
                },
            ],
        );
        // equal bits in groups of 32 and 64 share the group of 32
        expect_runs(
            &[spec(4, 64), spec(4, 32)],
            &ATT,
            &[Run {
                bits: 4,
                group: 32,
                members: 0b11,
                rows: 12800,
            }],
        );
        expect_runs(
            &[spec(6, 32), spec(6, 32), spec(6, 32), spec(6, 32)],
            &ATT,
            &[Run {
                bits: 6,
                group: 32,
                members: 0b1111,
                rows: 13952,
            }],
        );
    }

    /// The run grouping's refusals.
    #[test]
    fn the_run_grouping_refuses_empty_wide_and_overflowing_stacks() {
        let mut buf = [Run::default(); 1];
        assert_eq!(
            runs_of(&[], &[], &mut buf).err(),
            Some(RunError::EmptyLaneStack)
        );
        assert_eq!(
            runs_of(&[spec(6, 64)], &[], &mut buf).err(),
            Some(RunError::EmptyLaneStack)
        );
        let sixteen: Vec<affine::Spec> = (0..17).map(|_| spec(6, 64)).collect();
        let rows = vec![1; 17];
        assert_eq!(
            runs_of(&sixteen, &rows, &mut buf).err(),
            Some(RunError::TooManyLaneMembers)
        );
        assert_eq!(
            runs_of(&[spec(6, 64), spec(8, 64)], &[1, 1], &mut buf).err(),
            Some(RunError::TooManyLaneRuns)
        );
    }

    /// The tiling rule (pack_lane_test.zig:88's GDN rows): 32 divides or it
    /// does not.
    #[test]
    fn a_run_tiles_only_when_32_divides_its_rows() {
        assert!(tiled(10240));
        assert!(!tiled(6192));
        assert!(!tiled(48));
    }

    /// The word permutation: a 2x2 word block transposed, group by group.
    #[test]
    fn the_word_permutation_tiles_rows_and_keeps_groups_innermost() {
        let flat: Vec<u8> = [10u32, 11, 12, 13]
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect();
        // rows 2, kw 2, nt 2, w 1: one tile, two groups
        let out = tile_weight(&flat, 2, 2, 2, 1);
        let words: Vec<u32> = out
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, [10, 12, 11, 13]);
    }
}
