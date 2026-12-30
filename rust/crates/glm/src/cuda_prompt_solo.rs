//! A solo prompt pass (`TF_GLM_CHUNK_SOLO`): two grid chunks in one pass,
//! while no other stream decodes.
//!
//! Port of the host rules of `zig/src/families/glm/cuda_prompt_solo.zig`
//! (87 lines). Upstream reads the live `Engine`/`Forward` (`e.bp.rows`,
//! `e.cur.st`, `e.snaps`, `marks`, `images`); the port names those fields in
//! [`Choice`] (labelled adaptation) and reads the row constants from the
//! existing GLM host modules (`cuda_pages`/`cuda_snapshot_layout`, matching
//! `cuda_state.zig:20`/`:28`/`:30`). `mtpRows` drives the CUDA forward's MTP
//! mode (`fw.Forward.mtpMode`, `cuda_engine_shares.setMtpLen`), which is
//! device-bound and not ported here.

use std::collections::HashMap;

use crate::cuda_pages::SNAP_GRID;
use crate::cuda_snapshot_layout::INDEX_RING;

/// A prompt chunk's rows (`cuda_state.zig:20  prefill_rows`).
pub const PREFILL_ROWS: usize = SNAP_GRID;
/// Index-key and gate rows a DSA cache holds (`cuda_state.zig:28  index_ring`).
pub const SOLO_ROWS: usize = INDEX_RING;

/// Whether a stream besides `own` is past its prompt pass (its lane's `fill`
/// is `None`): a solo pass would hold up its rounds.
///
/// Upstream: `cuda_prompt_solo.zig:8  pub fn othersDecode`.
pub fn others_decode<K, V>(
    lanes: &HashMap<K, V>,
    own: &K,
    fill: impl Fn(&V) -> Option<usize>,
) -> bool
where
    K: Eq + std::hash::Hash,
{
    tensorfold_lanes::solo_chunk::others_decode(lanes, own, fill)
}

/// The rows an engine sizes its prompt buffers for: at start, as they hold
/// memory all the time.
///
/// Upstream: `cuda_prompt_solo.zig:13  pub fn bufferRows`.
#[must_use]
pub fn buffer_rows(on: bool) -> usize {
    if on { SOLO_ROWS } else { PREFILL_ROWS }
}

/// Whether a pass at `start` of a `len`-id prompt can reach past the next grid
/// point: two rows, and no mark at it.
///
/// Upstream: `cuda_prompt_solo.zig:18  pub fn takesTwo`.
#[must_use]
pub fn takes_two(start: usize, len: usize, marks: &[u32]) -> bool {
    let next = start + PREFILL_ROWS;
    next + 1 < len && !marks.contains(&(next as u32)) // one row: a chunk's part as sent
}

/// Whether a pass at `start` to `rows` rebases the index rings where chunks
/// one at a time do: at its start, or not.
///
/// Upstream: `cuda_prompt_solo.zig:24  pub fn ringsAgree`.
#[must_use]
pub fn rings_agree(base: usize, ring: usize, start: usize, rows: usize) -> bool {
    start + PREFILL_ROWS > base + ring || start + rows <= base + ring
}

/// The rows a solo pass takes at `start` of a `len`-id prompt.
///
/// Upstream: `cuda_prompt_solo.zig:29  fn rowsAt`. A saturating subtraction
/// stands for upstream's `len - start` on malformed `start > len` input
/// (labelled adaptation).
#[must_use]
pub fn rows_at(start: usize, len: usize) -> usize {
    len.saturating_sub(start).min(SOLO_ROWS)
}

/// The engine fields the step choice reads (`bp.rows`, `prompt_logprobs`,
/// `prompt_profs[3]`, `cur.cuts`, `images.rowCount()`, `cur.st.base`/
/// `ring_rows`, and the resumed snapshot's `bases[0]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choice<'a> {
    pub bp_rows: usize,
    pub prompt_logprobs: bool,
    /// `prompt_profs[3] != null`
    pub prompt_prof: bool,
    /// `cur.cuts.items.len`
    pub cuts: usize,
    /// `images.rowCount()` (0: no images)
    pub image_rows: usize,
    pub base: usize,
    pub ring_rows: usize,
    /// Upstream `from` + `e.snaps.get(r.id)`: `base` is `None` when the
    /// snapshot is absent, mirroring `orelse return false`.
    pub resume: Option<ResumeBase>,
    pub marks: &'a [u32],
}

/// A resumed step's snapshot lookup (`cuda_engine_types.zig:29  Snap.bases[0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResumeBase {
    pub id: u64,
    pub base: Option<usize>,
}

/// Rank 0's choice for the step at `start`; not beside what reads a chunk's
/// rows, nor with request starts (cut there).
///
/// Upstream: `cuda_prompt_solo.zig:34  pub fn at`.
#[must_use]
pub fn at(c: &Choice<'_>, start: usize, len: usize) -> bool {
    if c.bp_rows < SOLO_ROWS || c.prompt_logprobs || c.prompt_prof || c.cuts > 0 {
        return false;
    }
    if c.image_rows > 0 {
        return false;
    }
    if !takes_two(start, len, c.marks) {
        return false;
    }
    // a resumed step restores its kept state, and the rings' base, after this choice
    let base = match c.resume {
        None => c.base,
        Some(r) => match r.base {
            Some(b) => b,
            None => return false,
        },
    };
    rings_agree(base, c.ring_rows, start, rows_at(start, len))
}

/// Whether a pass of `rows` past a chunk may run: `at`'s rule on every rank,
/// its kept state restored.
///
/// Upstream: `cuda_prompt_solo.zig:44  pub fn allowed`.
#[must_use]
pub fn allowed(c: &Choice<'_>, start: usize, rows: usize) -> bool {
    if c.bp_rows < rows || c.prompt_logprobs || c.cuts > 0 {
        return false;
    }
    rings_agree(c.base, c.ring_rows, start, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prompt_solo.zig:63  test "a solo pass: rows past the
    /// next grid point, and no mark at it"`.
    #[test]
    fn a_solo_pass_rows_past_the_next_grid_point_and_no_mark_at_it() {
        let c = PREFILL_ROWS;
        assert!(takes_two(0, c + 2, &[]));
        assert!(!takes_two(0, c + 1, &[])); // its part would read as a chunk and the next id
        assert!(!takes_two(0, c, &[])); // one chunk to the end
        assert!(!takes_two(c, 2 * c, &[]));
        assert!(takes_two(2 * c, 5 * c, &[]));
        assert!(!takes_two(0, 3 * c, &[c as u32])); // a state kept at the next chunk: that chunk starts a step
        assert!(takes_two(0, 3 * c, &[(2 * c) as u32, (3 * c) as u32])); // marks past the pass
    }

    /// Mirrors `cuda_prompt_solo.zig:74  test "a solo pass rebases the ring
    /// s where chunks one at a time do"`.
    #[test]
    fn a_solo_pass_rebases_the_rings_where_chunks_one_at_a_time_do() {
        let c = PREFILL_ROWS;
        assert!(rings_agree(0, 2 * c, 0, 2 * c)); // neither rebases
        assert!(!rings_agree(0, 2 * c, c, 2 * c)); // chunks rebase at the second, a pass at its first
        assert!(!rings_agree(0, 2 * c, c, c + 1));
        assert!(rings_agree(0, 2 * c, 2 * c, 2 * c)); // both at the pass's start
        assert!(rings_agree(c, 2 * c, c, 2 * c));
    }

    /// Mirrors `cuda_prompt_solo.zig:83  test "a solo pass fits a whole ring
    /// once it rebases, and its buffers only when asked"`.
    #[test]
    fn a_solo_pass_fits_a_whole_ring_once_it_rebases_and_its_buffers_only_when_asked() {
        assert_eq!(SOLO_ROWS, INDEX_RING);
        assert_eq!(PREFILL_ROWS, buffer_rows(false));
        assert_eq!(SOLO_ROWS, buffer_rows(true));
    }

    /// Port-added: pins `at`/`allowed` guards, resumed snapshot base and
    /// `rowsAt` over the same row constants.
    #[test]
    fn solo_choice_guards_resume_base_and_allowed_rules() {
        let c = PREFILL_ROWS;
        let mut ch = Choice {
            bp_rows: SOLO_ROWS,
            base: 0,
            ring_rows: 2 * c,
            ..Choice::default()
        };
        assert!(at(&ch, 0, 2 * c + 2));
        assert!(!at(&ch, c, 2 * c + 2)); // rings disagree
        assert!(at(&ch, 2 * c, 5 * c));
        ch.bp_rows = SOLO_ROWS - 1;
        assert!(!at(&ch, 0, 2 * c + 2));
        ch.bp_rows = SOLO_ROWS;
        ch.prompt_logprobs = true;
        assert!(!at(&ch, 0, 2 * c + 2));
        ch.prompt_logprobs = false;
        ch.prompt_prof = true;
        assert!(!at(&ch, 0, 2 * c + 2));
        ch.prompt_prof = false;
        ch.cuts = 1;
        assert!(!at(&ch, 0, 2 * c + 2));
        ch.cuts = 0;
        ch.image_rows = 1;
        assert!(!at(&ch, 0, 2 * c + 2));
        ch.image_rows = 0;
        let marks = [c as u32];
        ch.marks = &marks;
        assert!(!at(&ch, 0, 3 * c));
        ch.resume = Some(ResumeBase {
            id: 7,
            base: Some(c),
        });
        assert!(at(&ch, c, 2 * c + c));
        ch.resume = Some(ResumeBase { id: 7, base: None });
        assert!(!at(&ch, 0, 2 * c + 2));
        ch.resume = None;
        ch.marks = &[];

        assert!(allowed(&ch, 0, 2 * c));
        // allowed ignores marks and resumes, and checks only rows/cuts/logprobs
        ch.marks = &marks;
        assert!(allowed(&ch, 0, 2 * c));
        ch.marks = &[];
        ch.bp_rows = 2 * c - 1;
        assert!(!allowed(&ch, 0, 2 * c));
        ch.bp_rows = SOLO_ROWS;
        ch.cuts = 1;
        assert!(!allowed(&ch, 0, c));
        ch.cuts = 0;
        ch.prompt_logprobs = true;
        assert!(!allowed(&ch, 0, c));
        assert_eq!(2 * c - 3, rows_at(3, 2 * c));
        assert_eq!(SOLO_ROWS, rows_at(0, 5 * c));
        assert_eq!(0, rows_at(10, 3)); // labelled saturating adaptation

        let mut lanes = HashMap::new();
        lanes.insert(0u32, Some(4usize));
        lanes.insert(1u32, None);
        assert!(others_decode(&lanes, &0, |fill| *fill));
        assert!(!others_decode(&lanes, &1, |fill| *fill));
    }
}
