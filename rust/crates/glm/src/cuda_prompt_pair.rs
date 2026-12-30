//! A prompt step of two chunks in one pass (`TF_GLM_PROMPT_PAIR`): each
//! chunk's exchanges under the other's sites.
//!
//! Port of the host rules of `zig/src/families/glm/cuda_prompt_pair.zig`
//! (190 lines): `min_rows`, `wanted`, `takesTwo`, `ringsAgree`, the step
//! choice (`pairedAt` over [`PairChoice`], a labelled safe adaptation for the
//! live `Engine` reads), and the `uploadIds` token-id order check over a
//! closure seam. The device `Pair` twin (`Buffers.initTwin`/`Pieces.initTwin`
//! /`DeviceBuffer`), `piecesOf` (pointer identity of engine buffers) and
//! `prefill` (forward, gate, snapshots, commit, device uploads) are bound to
//! the unported CUDA engine and are documented gaps here.

use crate::cuda_pages::SNAP_GRID;
use crate::cuda_snapshot_layout::INDEX_RING;
use crate::dflash::{DflashError, check_token_ids};

/// A prompt chunk's rows (`cuda_state.zig:20  prefill_rows`).
pub const PREFILL_ROWS: usize = SNAP_GRID;
/// Index-key and gate rows a DSA cache holds (`cuda_state.zig:28  index_ring`).
pub const SOLO_ROWS: usize = INDEX_RING;

/// The fewest rows a paired step's second chunk takes: a shorter one's sites
/// end before the first's exchanges do.
///
/// Upstream: `cuda_prompt_pair.zig:11  pub const min_rows`.
pub const MIN_ROWS: usize = PREFILL_ROWS / 4;

/// Whether an engine makes the pair's twin: `TF_GLM_PROMPT_PAIR` on, no solo
/// passes, and ranks to hide exchanges from.
///
/// Upstream: `cuda_prompt_pair.zig:37  pub fn wanted`.
#[must_use]
pub fn wanted(on: bool, solo: bool, world: usize) -> bool {
    on && !solo && world > 1
}

/// Whether a step at `start` of a `len`-id prompt takes the next chunk too:
/// `min_rows` or more there, and no mark at it.
///
/// Upstream: `cuda_prompt_pair.zig:42  pub fn takesTwo`.
#[must_use]
pub fn takes_two(start: usize, len: usize, world: usize, marks: &[u32]) -> bool {
    let next = start + PREFILL_ROWS;
    if next >= len || len - next < MIN_ROWS.max(world) {
        return false;
    }
    !marks.contains(&(next as u32))
}

/// Whether a pair at `start` (`b` of `rb` rows) rebases the index rings where
/// chunks one at a time do: at `a`, or not.
///
/// Upstream: `cuda_prompt_pair.zig:49  pub fn ringsAgree`.
#[must_use]
pub fn rings_agree(base: usize, ring: usize, start: usize, rb: usize) -> bool {
    let ra = PREFILL_ROWS;
    start + ra > base + ring || start + ra + rb <= base + ring
}

/// The engine fields `pairedAt` reads (`e.pair`, `e.settings.pair`, `drafter`,
/// `prompt_logprobs`, `prompt_profs[3]`, `cur.cuts`, `e.pieces.count`,
/// `settings.split`, `share.world`, marks, `cur.st.base`/`ring_rows`, and the
/// resumed snapshot's `bases[0]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairChoice<'a> {
    pub has_pair: bool,
    pub settings_pair: bool,
    pub drafter: bool,
    pub prompt_logprobs: bool,
    /// `prompt_profs[3] != null`
    pub prompt_prof: bool,
    /// `cur.cuts.items.len`
    pub cuts: usize,
    pub pieces_count: usize,
    pub settings_split: bool,
    pub world: usize,
    pub base: usize,
    pub ring_rows: usize,
    /// Upstream `from` + `e.snaps.get(r.id)`: `base` is `None` when absent.
    pub resume: Option<ResumeBase>,
    pub marks: &'a [u32],
}

/// A resumed step's snapshot lookup (`cuda_engine_types.zig:29  Snap.bases[0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResumeBase {
    pub id: u64,
    pub base: Option<usize>,
}

/// Rank 0's choice for the step at `start` (the others take the ids it
/// sends); not with a drafter, prompt rows or prof.
///
/// Upstream: `cuda_prompt_pair.zig:62  pub fn pairedAt`.
#[must_use]
pub fn paired_at(c: &PairChoice<'_>, start: usize, len: usize) -> bool {
    if !c.has_pair || !c.settings_pair || c.drafter || c.prompt_logprobs || c.prompt_prof {
        return false;
    }
    if c.cuts > 0 {
        return false; // a paired step would step over a request start
    }
    if c.pieces_count == 1 && !c.settings_split {
        return false; // run takes such a chunk whole
    }
    if !takes_two(start, len, c.world, c.marks) {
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
    rings_agree(
        base,
        c.ring_rows,
        start,
        (len - start - PREFILL_ROWS).min(PREFILL_ROWS),
    )
}

/// Check both chunks' ids before either upload (upstream `uploadIds`,
/// `cuda_prompt_pair.zig:142`); the closure plays `copy_source.enqueue`'s
/// target slot and bytes. Upstream's test plants a failing `cuMemHostAlloc`
/// to prove no upload ran for invalid ids; the port's counter does the same.
///
/// # Errors
/// [`DflashError::BadTokenId`] before any upload call, else the uploader's
/// error unchanged.
pub fn upload_ids_pair<F>(
    ids_a: &[i32],
    ids_b: &[i32],
    vocab: u32,
    upload: &mut F,
) -> Result<(), DflashError>
where
    F: FnMut(usize, &[i32]) -> Result<(), DflashError>,
{
    check_token_ids(ids_a, vocab)?;
    check_token_ids(ids_b, vocab)?;
    upload(0, ids_a)?;
    upload(1, ids_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prompt_pair.zig:130  test "a prompt step takes the next
    /// chunk when it holds min_rows or more and no kept state starts there"`.
    #[test]
    fn a_prompt_step_takes_the_next_chunk_when_it_holds_min_rows_or_more_and_no_kept_state_starts_there()
     {
        let c = PREFILL_ROWS;
        assert!(takes_two(0, 2 * c, 3, &[]));
        assert!(takes_two(0, c + MIN_ROWS, 3, &[]));
        assert!(!takes_two(0, c + MIN_ROWS - 1, 3, &[])); // a shorter tail goes alone
        assert!(!takes_two(0, c, 3, &[]));
        assert!(!takes_two(c, 2 * c, 3, &[])); // the prompt's last chunk
        assert!(takes_two(2 * c, 5 * c, 3, &[]));
        assert!(!takes_two(0, 3 * c, 3, &[c as u32])); // a state kept at the next chunk's start: that chunk starts a step
        assert!(takes_two(0, 3 * c, 3, &[(2 * c) as u32, (3 * c) as u32])); // marks past the pair
    }

    /// Mirrors `cuda_prompt_pair.zig:149  test "a pair rebases the index rings
    /// where a chunk at a time would, so a ring based at chunk 0 pairs from
    /// chunk 2"`.
    #[test]
    fn a_pair_rebases_the_index_rings_where_a_chunk_at_a_time_would() {
        let c = PREFILL_ROWS;
        assert!(rings_agree(0, 2 * c, 0, c)); // neither rebases
        assert!(!rings_agree(0, 2 * c, c, c)); // a chunk at a time rebases at b's start, a pair at a's
        assert!(!rings_agree(0, 2 * c, c, 1));
        assert!(rings_agree(0, 2 * c, 2 * c, c)); // both at a's start
        assert!(rings_agree(c, 2 * c, c, c));
    }

    /// Mirrors `cuda_prompt_pair.zig:158  test "only ranks that exchange make
    /// the twin: TP=1 has no exchanges to hide"`.
    #[test]
    fn only_ranks_that_exchange_make_the_twin_tp1_has_no_exchanges_to_hide() {
        assert!(!wanted(true, false, 1));
        assert!(wanted(true, false, 2));
        assert!(!wanted(false, false, 3));
    }

    /// Mirrors `cuda_prompt_pair.zig:164  test "a server with solo passes holds
    /// no twin: they take the pair's steps"`.
    #[test]
    fn a_server_with_solo_passes_holds_no_twin_they_take_the_pairs_steps() {
        assert!(!wanted(true, true, 2));
        assert!(!wanted(true, true, 3));
    }

    /// Mirrors `cuda_prompt_pair.zig:169  test "GLM embedding: paired prefill
    /// checks both ID slices before either upload"` over the closure seam.
    #[test]
    fn glm_embedding_paired_prefill_checks_both_id_slices_before_either_upload() {
        let calls = std::cell::Cell::new(0usize);
        let mut upload = |_slot: usize, _ids: &[i32]| {
            calls.set(calls.get() + 1);
            Err(DflashError::NotReady)
        };
        for ids in [
            [[128, 0], [0, 0]],
            [[0, 0], [128, 0]],
            [[-1, 0], [0, 0]],
            [[0, 0], [0, -1]],
        ] {
            assert_eq!(
                upload_ids_pair(&ids[0], &ids[1], 128, &mut upload),
                Err(DflashError::BadTokenId)
            );
            assert_eq!(0, calls.get());
        }
        assert_eq!(
            upload_ids_pair(&[127, 0], &[127, 0], 128, &mut upload),
            Err(DflashError::NotReady)
        );
        // the first upload was attempted and refused before the second
        assert_eq!(1, calls.get());
    }

    /// Port-added: pins `pairedAt`'s guards, split rule, marks and resumed
    /// snapshot base over the same row constants.
    #[test]
    fn paired_choice_guards_split_and_resume_base() {
        let c = PREFILL_ROWS;
        let mut ch = PairChoice {
            has_pair: true,
            settings_pair: true,
            pieces_count: 2,
            world: 2,
            base: 0,
            ring_rows: 2 * c,
            ..PairChoice::default()
        };
        assert!(paired_at(&ch, 0, 2 * c));
        assert!(!paired_at(&ch, c, 2 * c)); // the prompt's last chunk
        ch.has_pair = false;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.has_pair = true;
        ch.settings_pair = false;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.settings_pair = true;
        ch.drafter = true;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.drafter = false;
        ch.prompt_logprobs = true;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.prompt_logprobs = false;
        ch.prompt_prof = true;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.prompt_prof = false;
        ch.cuts = 1;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.cuts = 0;
        ch.pieces_count = 1;
        assert!(!paired_at(&ch, 0, 2 * c));
        ch.settings_split = true;
        assert!(paired_at(&ch, 0, 2 * c));
        ch.settings_split = false;
        ch.pieces_count = 2;
        ch.world = 1024;
        assert!(!paired_at(&ch, 0, c + 1023)); // len-next < max(min_rows, world)
        assert!(paired_at(&ch, 0, c + 1024));
        ch.world = 2;
        let marks = [c as u32];
        ch.marks = &marks;
        assert!(!paired_at(&ch, 0, 3 * c));
        ch.marks = &[];
        ch.resume = Some(ResumeBase {
            id: 3,
            base: Some(c),
        });
        assert!(paired_at(&ch, c, 3 * c));
        ch.resume = Some(ResumeBase { id: 3, base: None });
        assert!(!paired_at(&ch, 0, 2 * c));
        assert_eq!(PREFILL_ROWS, SOLO_ROWS / 2);
    }
}
