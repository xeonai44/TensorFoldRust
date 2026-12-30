//! Where a GLM prompt pass cuts: every 2,048 rows, or sooner at request
//! starts; a pass resumes only at a cold cut.
//!
//! Port of `zig/src/families/glm/cuda_prompt_cuts.zig` (280 lines): the
//! constants of `cuda_state.zig:20`/`:28`/`:30` (`prefill_rows`, `index_ring`,
//! `solo_rows`), the cut grid, request-start validation, the cold-pass digest
//! and a capped step's grid. `declared` upstream copies a `lanes.backend.Backend`
//! struct with `chunk_invariant = dsa`; this port's backend is a trait, so that
//! field is read through the trait's own `chunk_invariant` method instead
//! (labelled adaptation).

use tensorfold_core::wyhash::Wyhash;
use tensorfold_lanes::step_cap;

/// A prompt chunk's rows (`cuda_state.zig:20  pub const prefill_rows`).
pub const PREFILL_ROWS: usize = 2048;
/// Index-key and gate rows a DSA cache holds (`cuda_state.zig:28`).
pub const INDEX_RING: usize = 2 * PREFILL_ROWS;
/// A solo prompt pass's rows (`cuda_state.zig:30  pub const solo_rows`).
pub const SOLO_ROWS: usize = INDEX_RING;
/// Full GLM-5.3's capped steps cut inside a cold chunk every cap_grid rows
/// from the chunk's start (`cuda_prompt_cuts.zig:7  pub const cap_grid`).
pub const CAP_GRID: usize = 128;

/// The refusals upstream spells `error.BadCuts` and `error.BadChunk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadCuts,
    BadChunk,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadCuts => "BadCuts",
            Error::BadChunk => "BadChunk",
        })
    }
}

impl std::error::Error for Error {}

/// Where a pass from `at` over `len` rows ends its chunk: `PREFILL_ROWS` on,
/// or the next of `cuts` before that.
///
/// Upstream: `cuda_prompt_cuts.zig:11  pub fn nextCut`.
#[must_use]
pub fn next_cut(len: usize, cuts: &[u32], at: usize) -> usize {
    let mut end = len.min(at + PREFILL_ROWS);
    for &c in cuts {
        if c as usize > at {
            end = end.min(c as usize);
            break;
        }
    }
    end
}

/// Whether a cold pass over `len` rows (from 0) starts a chunk at `pos`.
///
/// Upstream: `cuda_prompt_cuts.zig:21  pub fn coldCut`.
#[must_use]
pub fn cold_cut(len: usize, cuts: &[u32], pos: usize) -> bool {
    let mut at = 0usize;
    while at < pos && at < len {
        at = next_cut(len, cuts, at);
    }
    at == pos
}

/// A cold pass's chunk starts below `at` as a digest; 0 on the plain grid
/// (a pass cut from `at` on chunks so too).
///
/// Upstream: `cuda_prompt_cuts.zig:28  pub fn below`.
#[must_use]
pub fn below(cuts: &[u32], at: u32) -> u64 {
    let mut h = Wyhash::init(0);
    let mut grid = true;
    let mut p: u32 = 0;
    while p < at {
        grid = grid && p as usize % PREFILL_ROWS == 0;
        h.update(&p.to_ne_bytes());
        p = next_cut(at as usize, cuts, p as usize) as u32;
    }
    if grid { 0 } else { h.final_() | 1 }
}

/// A state kept at `at` with digest `kept_below` serves a pass over `len`
/// rows: a cold cut there, over the same chunks.
///
/// Upstream: `cuda_prompt_cuts.zig:40  pub fn resumes`.
#[must_use]
pub fn resumes(len: usize, cuts: &[u32], at: u32, kept_below: u64) -> bool {
    cold_cut(len, cuts, at as usize) && kept_below == below(cuts, at)
}

/// Rank 0's step rows from `start` (`Leader.chunk`): a solo or paired step's
/// if `wide`, else to the next cut.
///
/// Upstream: `cuda_prompt_cuts.zig:45  pub fn leaderRows`.
#[must_use]
pub fn leader_rows(len: usize, cuts: &[u32], start: usize, wide: bool) -> usize {
    if wide {
        SOLO_ROWS
    } else {
        next_cut(len, cuts, start) - start
    }
}

/// A sequence's request chunk starts (`TF_GLM_REQUEST_STARTS`) into `list`:
/// ascending and after 0, else `BadCuts`; a refusal leaves `list` unchanged.
///
/// Upstream: `cuda_prompt_cuts.zig:50  pub fn set`.
///
/// # Errors
/// [`Error::BadCuts`] for a zero, duplicate or descending start.
pub fn set(list: &mut Vec<u32>, cuts: &[u32]) -> Result<(), Error> {
    for (i, &c) in cuts.iter().enumerate() {
        if c == 0 || (i > 0 && c <= cuts[i - 1]) {
            return Err(Error::BadCuts);
        }
    }
    list.clear();
    list.extend_from_slice(cuts);
    Ok(())
}

/// A prompt step's rows from `start` with `part_len` ids: to the next cut,
/// or a solo pass's when `part_len` holds more.
///
/// Upstream: `cuda_prompt_cuts.zig:57  pub fn stepRows`.
///
/// # Errors
/// [`Error::BadChunk`] from an uncut or non-cold start, or a solo step over
/// request starts.
pub fn step_rows(len: usize, cuts: &[u32], start: usize, part_len: usize) -> Result<usize, Error> {
    if start >= len || !cold_cut(len, cuts, start) {
        return Err(Error::BadChunk);
    }
    if part_len <= PREFILL_ROWS + 1 {
        return Ok(next_cut(len, cuts, start) - start);
    }
    if !cuts.is_empty() {
        return Err(Error::BadChunk); // a solo pass would step over a request start
    }
    Ok((len - start).min(SOLO_ROWS))
}

/// The cold cut at or below `pos`: where the chunk a step at `pos` lies in
/// starts.
///
/// Upstream: `cuda_prompt_cuts.zig:72  pub fn chunkStart`.
#[must_use]
pub fn chunk_start(len: usize, cuts: &[u32], pos: usize) -> usize {
    let mut at = 0usize;
    loop {
        let next = next_cut(len, cuts, at);
        if next > pos || next >= len {
            return at;
        }
        at = next;
    }
}

/// A capped step's end from `start` under the lane host's `max_rows` (0: none):
/// on its chunk's grid, up to the cut.
///
/// Upstream: `cuda_prompt_cuts.zig:82  pub fn cappedEnd`.
#[must_use]
pub fn capped_end(len: usize, cuts: &[u32], start: usize, max_rows: u32) -> usize {
    let cold = next_cut(len, cuts, chunk_start(len, cuts, start));
    step_cap::end(start, cold, max_rows, CAP_GRID)
}

/// A capped step's `rows` from `start` (every rank's check): from the chunk's
/// grid, to the grid or to the cold cut.
///
/// Upstream: `cuda_prompt_cuts.zig:88  pub fn cappedRows`.
///
/// # Errors
/// [`Error::BadChunk`] for a start past the prompt, zero rows, an off-grid
/// start or end, or rows past the cold cut.
pub fn capped_rows(len: usize, cuts: &[u32], start: usize, rows: usize) -> Result<usize, Error> {
    if start >= len || rows == 0 {
        return Err(Error::BadChunk);
    }
    let from = chunk_start(len, cuts, start);
    let cold = next_cut(len, cuts, from);
    if (start - from) % CAP_GRID != 0 || start + rows > cold {
        return Err(Error::BadChunk);
    }
    if start + rows != cold && rows % CAP_GRID != 0 {
        return Err(Error::BadChunk);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prompt_cuts.zig:97` test "glm request starts: with no
    /// cuts a pass cuts every prefill_rows rows from 0, as before".
    #[test]
    fn no_cuts_a_pass_cuts_every_prefill_rows_rows_from_zero() {
        let m = PREFILL_ROWS;
        let len = 5 * m + 7;
        assert_eq!(m, next_cut(len, &[], 0));
        assert_eq!(len, next_cut(len, &[], 5 * m));
        for k in 0..6 {
            assert!(cold_cut(len, &[], k * m));
        }
        assert!(!cold_cut(len, &[], m + 1));
        assert!(!cold_cut(len, &[], m - 1));
    }

    /// Mirrors `cuda_prompt_cuts.zig:107` test "glm request starts: a request
    /// start ends the chunk before it, and the grid restarts from that start".
    #[test]
    fn a_request_start_ends_the_chunk_before_it_and_the_grid_restarts_from_that_start() {
        let m = PREFILL_ROWS;
        let len = 4 * m;
        let s = m + 300; // a message start between the first two grid points
        let cuts = [m as u32, s as u32, (s + m) as u32];
        assert_eq!(m, next_cut(len, &cuts, 0));
        assert_eq!(s, next_cut(len, &cuts, m));
        assert_eq!(s + m, next_cut(len, &cuts, s));
        assert_eq!(s + 2 * m, next_cut(len, &cuts, s + m)); // past the last start: the grid from it
        assert_eq!(len, next_cut(len, &cuts, s + 2 * m));
        assert!(cold_cut(len, &cuts, s));
        assert!(cold_cut(len, &cuts, s + m));
        assert!(!cold_cut(len, &cuts, 2 * m)); // the old grid point inside the chunk from `s`
        assert!(!cold_cut(len, &cuts, s + 1));
    }

    /// Mirrors `cuda_prompt_cuts.zig:123` test "glm request starts: a short
    /// chunk ends at a start inside the first grid step, and the prompt's end
    /// ends the last".
    #[test]
    fn a_short_chunk_ends_at_a_start_inside_the_first_grid_step_and_the_prompts_end_ends_the_last()
    {
        let cuts = [500u32, 1700];
        assert_eq!(500, next_cut(3000, &cuts, 0));
        assert_eq!(1700, next_cut(3000, &cuts, 500));
        assert_eq!(3000, next_cut(3000, &cuts, 1700));
        assert_eq!(1200, next_cut(1200, &cuts, 500));
        assert!(cold_cut(3000, &cuts, 500) && cold_cut(3000, &cuts, 1700));
        assert!(!cold_cut(3000, &cuts, PREFILL_ROWS));
    }

    /// Mirrors `cuda_prompt_cuts.zig:133` test "glm request starts: a step runs
    /// to the next cut, a solo step only without cuts, and only from a cold cut".
    #[test]
    fn a_step_runs_to_the_next_cut_a_solo_step_only_without_cuts_and_only_from_a_cold_cut() {
        let m = PREFILL_ROWS;
        assert_eq!(Ok(m), step_rows(3 * m, &[], 0, m + 1));
        assert_eq!(Ok(SOLO_ROWS), step_rows(3 * m, &[], 0, SOLO_ROWS + 1));
        assert_eq!(Ok(500), step_rows(3 * m, &[500], 0, 501));
        assert_eq!(Ok(m), step_rows(3 * m, &[500], 500, m + 1));
        assert_eq!(
            Err(Error::BadChunk),
            step_rows(3 * m, &[500], 0, SOLO_ROWS + 1)
        );
        assert_eq!(Err(Error::BadChunk), step_rows(3 * m, &[500], m, m + 1)); // the old grid point, not a cut here
        assert_eq!(Err(Error::BadChunk), step_rows(3 * m, &[], 3 * m, 1));
    }

    /// Mirrors `cuda_prompt_cuts.zig:144` test "glm request starts: starts 1
    /// and 2 rows apart each end a chunk, and a step from each runs to the next".
    #[test]
    fn starts_one_and_two_rows_apart_each_end_a_chunk_and_a_step_from_each_runs_to_the_next() {
        let m = PREFILL_ROWS;
        let len = 3 * m;
        let cuts = [1u32, 2, 1000, 1001, 1003]; // closer than GLM's request_min_chunk asks for: the cuts still hold
        let ends = [1usize, 2, 1000, 1001, 1003, 1003 + m, 1003 + 2 * m, len];
        let mut at = 0usize;
        for end in ends {
            assert_eq!(end, next_cut(len, &cuts, at));
            assert!(cold_cut(len, &cuts, at));
            assert_eq!(Ok(end - at), step_rows(len, &cuts, at, end - at + 1));
            at = end;
        }
        assert!(!cold_cut(len, &cuts, 1002));
        assert_eq!(Err(Error::BadChunk), step_rows(len, &cuts, 1002, 2));
    }

    /// The prompts and starts the digest test cuts.
    struct Pass {
        len: usize,
        cuts: &'static [u32],
    }

    const PASSES: [Pass; 9] = [
        Pass {
            len: 5 * PREFILL_ROWS + 7,
            cuts: &[],
        },
        Pass {
            len: 4 * PREFILL_ROWS,
            cuts: &[
                PREFILL_ROWS as u32,
                PREFILL_ROWS as u32 + 300,
                2 * PREFILL_ROWS as u32 + 300,
            ],
        },
        Pass {
            len: 3000,
            cuts: &[500, 1700],
        },
        Pass {
            len: 1200,
            cuts: &[500, 1700],
        },
        Pass {
            len: 3 * PREFILL_ROWS,
            cuts: &[500],
        },
        Pass {
            len: 3 * PREFILL_ROWS,
            cuts: &[1, 2, 1000, 1001, 1003],
        },
        Pass {
            len: 4 * PREFILL_ROWS,
            cuts: &[300, 2 * PREFILL_ROWS as u32],
        },
        Pass {
            len: 4 * PREFILL_ROWS,
            cuts: &[700, 2 * PREFILL_ROWS as u32],
        },
        Pass {
            len: 4 * PREFILL_ROWS,
            cuts: &[2 * PREFILL_ROWS as u32, 2 * PREFILL_ROWS as u32 + 500],
        },
    ];

    /// A cold pass's chunk starts below `at` (from 0), written out.
    fn starts_below(cuts: &[u32], at: usize, buf: &mut [usize]) -> usize {
        let mut n = 0usize;
        let mut p = 0usize;
        while p < at {
            buf[n] = p;
            n += 1;
            p = next_cut(at, cuts, p);
        }
        n
    }

    /// Mirrors `cuda_prompt_cuts.zig:185` test "glm request starts: a kept
    /// state's digest below `at` matches another pass's exactly where their
    /// chunks below do".
    #[test]
    fn a_kept_states_digest_below_at_matches_another_pass_exactly_where_their_chunks_below_do() {
        let m = PREFILL_ROWS;
        assert_eq!(0, below(&[], 2 * m as u32)); // the grid alone
        assert_eq!(0, below(&[m as u32], 2 * m as u32)); // a start on the grid cuts as the grid does
        assert_eq!(0, below(&[2 * m as u32, 2 * m as u32 + 500], 2 * m as u32)); // starts from `at` on don't count
        assert!(below(&[300, 2 * m as u32], 2 * m as u32) != 0);
        assert!(
            below(&[300, 2 * m as u32], 2 * m as u32) != below(&[700, 2 * m as u32], 2 * m as u32)
        );
        assert_eq!(
            below(&[300, 2 * m as u32], 2 * m as u32),
            below(&[300, 2 * m as u32, 3 * m as u32], 2 * m as u32)
        );
        let mut a_buf = [0usize; 64];
        let mut b_buf = [0usize; 64];
        let mut compared = 0usize;
        for a in &PASSES {
            for b in &PASSES {
                let mut at = 0usize;
                while at < a.len {
                    if at != 0 && at < b.len && cold_cut(b.len, b.cuts, at) {
                        let an = starts_below(a.cuts, at, &mut a_buf);
                        let bn = starts_below(b.cuts, at, &mut b_buf);
                        let same = a_buf[..an] == b_buf[..bn];
                        assert_eq!(same, below(a.cuts, at as u32) == below(b.cuts, at as u32));
                        compared += 1;
                    }
                    at = next_cut(a.len, a.cuts, at);
                }
            }
        }
        assert!(compared > 50);
    }

    /// Mirrors `cuda_prompt_cuts.zig:208` test "glm request starts: rank 0's
    /// step rows (Leader.chunk) are the rows each other rank sizes from its part".
    #[test]
    fn rank_zeros_step_rows_are_the_rows_each_other_rank_sizes_from_its_part() {
        for c in &PASSES {
            let mut start = 0usize;
            let mut steps = 0usize;
            while start < c.len {
                let left = c.len - start;
                let n = leader_rows(c.len, c.cuts, start, false);
                assert_eq!(
                    Ok(left.min(n)),
                    step_rows(c.len, c.cuts, start, left.min(n + 1))
                );
                let w = leader_rows(c.len, c.cuts, start, true); // a solo or paired step: two grid steps left
                if start + PREFILL_ROWS + 1 < c.len {
                    // prompt_solo.takesTwo; with starts rank 0 never steps wide
                    let wide = step_rows(c.len, c.cuts, start, left.min(w + 1));
                    if !c.cuts.is_empty() {
                        assert_eq!(Err(Error::BadChunk), wide);
                    } else {
                        assert_eq!(Ok(left.min(w)), wide);
                    }
                }
                start += left.min(n);
                steps += 1;
            }
            assert!(steps > 1);
        }
    }

    /// Mirrors `cuda_prompt_cuts.zig:229` test "glm request starts: starts must
    /// ascend after 0, and a refused list leaves the last one in place".
    #[test]
    fn starts_must_ascend_after_zero_and_a_refused_list_leaves_the_last_one_in_place() {
        let mut list = Vec::new();
        set(&mut list, &[300, 2348]).expect("valid starts");
        for bad in [&[0u32][..], &[300, 300][..], &[900, 300][..]] {
            assert_eq!(Err(Error::BadCuts), set(&mut list, bad));
            assert_eq!(&[300, 2348], list.as_slice());
        }
        set(&mut list, &[]).expect("empty starts");
        assert!(list.is_empty());
    }

    /// Mirrors `cuda_prompt_cuts.zig:241` test "glm capped steps: every cold
    /// cut lands, each step is on its chunk's grid, and every rank's check takes it".
    #[test]
    fn every_cold_cut_lands_each_step_is_on_its_chunks_grid_and_every_ranks_check_takes_it() {
        let caps = [512u32, 0, 128, 1000, 4096, 64, 300];
        for c in &PASSES {
            for first in 0..caps.len() {
                let mut at = 0usize;
                let mut i = first;
                let mut cold = 0usize; // the next cold cut a pass must land on
                while at < c.len {
                    if at == cold {
                        cold = next_cut(c.len, c.cuts, at);
                    }
                    let end = capped_end(c.len, c.cuts, at, caps[i % caps.len()]);
                    assert!(end > at && end <= cold);
                    assert_eq!(Ok(end - at), capped_rows(c.len, c.cuts, at, end - at));
                    if end != cold {
                        assert!((end - chunk_start(c.len, c.cuts, at)) % CAP_GRID == 0);
                    }
                    if caps[i % caps.len()] == 0 {
                        assert_eq!(cold, end);
                    }
                    at = end;
                    i += 1;
                }
                assert_eq!(c.len, at);
            }
        }
    }

    /// Mirrors `cuda_prompt_cuts.zig:260` test "glm capped steps: uncapped from
    /// a cold cut is rank 0's plain step; off-grid, short or long rows are refused".
    #[test]
    fn uncapped_from_a_cold_cut_is_rank_zeros_plain_step_and_bad_rows_are_refused() {
        for c in &PASSES {
            let mut at = 0usize;
            while at < c.len {
                assert_eq!(at, chunk_start(c.len, c.cuts, at));
                assert_eq!(
                    leader_rows(c.len, c.cuts, at, false),
                    capped_end(c.len, c.cuts, at, 0) - at
                );
                at = next_cut(c.len, c.cuts, at);
            }
        }
        let m = PREFILL_ROWS;
        let cuts = [500u32, 1700];
        assert_eq!(500, chunk_start(3000, &cuts, 500 + 3 * CAP_GRID));
        assert_eq!(
            Ok(2 * CAP_GRID),
            capped_rows(3 * m, &[], m + CAP_GRID, 2 * CAP_GRID)
        );
        assert_eq!(
            Ok(m - CAP_GRID),
            capped_rows(3 * m, &[], m + CAP_GRID, m - CAP_GRID)
        );
        assert_eq!(
            Err(Error::BadChunk),
            capped_rows(3 * m, &[], m + 1, CAP_GRID) // off the chunk's grid
        );
        assert_eq!(
            Err(Error::BadChunk),
            capped_rows(3 * m, &[], m, CAP_GRID + 1) // off grid, short of the cut
        );
        assert_eq!(
            Err(Error::BadChunk),
            capped_rows(3 * m, &[], m, m + CAP_GRID) // past the cold cut
        );
        assert_eq!(
            Err(Error::BadChunk),
            capped_rows(3000, &cuts, CAP_GRID, 500) // over the request start
        );
        assert_eq!(
            Ok(500 - 3 * CAP_GRID),
            capped_rows(3000, &cuts, 3 * CAP_GRID, 500 - 3 * CAP_GRID)
        );
        assert_eq!(Err(Error::BadChunk), capped_rows(3 * m, &[], 3 * m, 1));
        assert_eq!(Err(Error::BadChunk), capped_rows(3 * m, &[], 0, 0));
    }
}
