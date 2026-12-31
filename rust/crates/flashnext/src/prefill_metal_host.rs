//! Host planning of Flash Next's session-owned Metal prompt resources:
//! begin admission, stale-prefix restore choice, prompt call rows, chunk
//! admission, passed marks and finish guards.
//!
//! Port of the host portions of `zig/src/families/flashnext/prefill_metal.zig`
//! (`begin` `:21`-`:49`, `rows` `:54`-`:58`, `chunk` admission `:61`-`:80`,
//! `mark` `:120`-`:125`, `finish` `:134`-`:148`, `clear` `:150`-`:152`),
//! together with the `chunkRows` helper it calls (`replay.zig:135`-`:139`).
//! The `Backend`/`Session` bindings, image tower `build`/`release`, snapshot
//! restore calls, session maps and the Metal command encoders stay device /
//! engine gaps.

use tensorfold_core::stagger;

use crate::engine::SEG_MIN;
use crate::{marks, prompt, slots, window_config};

/// Rows a prompt chunk from `pos` may take (at most `want`): every row scores
/// the blocks before its end.
///
/// Upstream: `replay.zig:135  pub fn chunkRows`.
///
/// Labelled adaptation: the score product saturates instead of trapping on
/// absurd `pos`/`want` values.
#[must_use]
pub fn chunk_rows(pos: usize, want: usize) -> usize {
    let sc_words = prompt::PMAX * (window_config::TRAINED / 4);
    let mut rows = want;
    while rows > 64
        && rows.saturating_mul((pos.saturating_add(rows) / 4).saturating_add(1)) > sc_words
    {
        rows /= 2;
    }
    rows
}

/// The refusals of the Metal prompt-resource host (`prefill_metal.zig`'s
/// named errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyPrompt,
    PromptAlreadyStarted,
    NoFreeSlot,
    ContextFull,
    PositionMismatch,
    PromptOutOfStep,
    ChunkOutOfStep,
    PromptIncomplete,
    PromptStateNotNormalized,
    UnknownStream,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::EmptyPrompt => "EmptyPrompt",
            Error::PromptAlreadyStarted => "PromptAlreadyStarted",
            Error::NoFreeSlot => "NoFreeSlot",
            Error::ContextFull => "ContextFull",
            Error::PositionMismatch => "PositionMismatch",
            Error::PromptOutOfStep => "PromptOutOfStep",
            Error::ChunkOutOfStep => "ChunkOutOfStep",
            Error::PromptIncomplete => "PromptIncomplete",
            Error::PromptStateNotNormalized => "PromptStateNotNormalized",
            Error::UnknownStream => "UnknownStream",
        })
    }
}

impl std::error::Error for Error {}

/// The preferred slot fields `begin` checks (`prefill_metal.zig:27-29`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreferredSlot {
    pub used: bool,
    pub capacity: usize,
}

/// `begin`'s admission gates in upstream order: non-empty prompt, stream not
/// already filling, then a preferred slot's use and context fit.
///
/// Upstream: `prefill_metal.zig:22`-`:30`.
///
/// # Errors
/// [`Error::EmptyPrompt`], [`Error::PromptAlreadyStarted`],
/// [`Error::NoFreeSlot`] or [`Error::ContextFull`].
///
/// Labelled adaptation: the prompt + reply + reservation sum is checked
/// instead of trapping on overflow; overflow refuses `ContextFull`.
pub fn begin_check(
    prompt_len: usize,
    max_new: usize,
    already_started: bool,
    preferred: Option<PreferredSlot>,
) -> Result<(), Error> {
    if prompt_len == 0 {
        return Err(Error::EmptyPrompt);
    }
    if already_started {
        return Err(Error::PromptAlreadyStarted);
    }
    if let Some(slot) = preferred {
        if slot.used {
            return Err(Error::NoFreeSlot);
        }
        let fits = prompt_len
            .checked_add(max_new)
            .and_then(|v| v.checked_add(slots::WINDOW))
            .is_some_and(|v| v <= slot.capacity);
        if !fits {
            return Err(Error::ContextFull);
        }
    }
    Ok(())
}

/// What a saved prefix does at `begin`: restore at its position, or mark the
/// stream's reuse failed and start from zero.
///
/// Upstream: `prefill_metal.zig:35`-`:40`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restore {
    Restore(usize),
    Failed,
}

/// A saved state restores only strictly inside both the prompt and the slot's
/// capacity; otherwise `begin` sets `stream.reuse_failed`.
///
/// Upstream: `prefill_metal.zig:36`-`:39`.
#[must_use]
pub fn restore(saved_at: usize, prompt_len: usize, capacity: usize) -> Restore {
    if saved_at < prompt_len && saved_at < capacity {
        Restore::Restore(saved_at)
    } else {
        Restore::Failed
    }
}

/// The rows one prompt call takes from `at` to `end` at the model's prompt
/// `step`: a staggered call when segments are on, else one chunk capped by
/// `chunkRows`.
///
/// Upstream: `prefill_metal.zig:54  pub fn rows`.
#[must_use]
pub fn rows(at: usize, end: usize, step: usize, segmented: bool) -> stagger::Call {
    let step = chunk_rows(at, step);
    let left = end - at;
    if segmented {
        stagger::next(left, step, SEG_MIN)
    } else {
        stagger::Call {
            rows: left.min(step),
            parts: 1,
        }
    }
}

/// `chunk`'s admission gates: the session must stand at `at` and the planned
/// call must take exactly `n` rows.
///
/// Upstream: `prefill_metal.zig:62`-`:78`.
///
/// # Errors
/// [`Error::PositionMismatch`] when `pos != at`;
/// [`Error::ChunkOutOfStep`] when the staggered/step call's rows differ from
/// `n`.
pub fn chunk_check(
    pos: usize,
    at: usize,
    n: usize,
    step: usize,
    segmented: bool,
) -> Result<stagger::Call, Error> {
    if pos != at {
        return Err(Error::PositionMismatch);
    }
    let step = chunk_rows(at, step);
    let call = if segmented {
        stagger::next(n, step, SEG_MIN)
    } else {
        stagger::Call {
            rows: n.min(step),
            parts: 1,
        }
    };
    if call.rows != n {
        return Err(Error::ChunkOutOfStep);
    }
    Ok(call)
}

/// The marks a prompt call from `at` past `end` runs past, as call rows: the
/// first `MARKS` marks strictly inside `(at, end)` when the backend taps.
///
/// Upstream: `prefill_metal.zig:81`-`:87`.
///
/// Labelled adaptation: returns an owned `Vec` of at most [`marks::MARKS`]
/// entries instead of filling a fixed caller buffer with a count.
#[must_use]
pub fn inside_marks(stream_marks: &[u32], at: u32, end: u32, taps: bool) -> Vec<u32> {
    let mut inside = Vec::new();
    if taps {
        for &mk in stream_marks {
            if mk > at && mk < end && inside.len() < marks::MARKS {
                inside.push(mk - at);
            }
        }
    }
    inside
}

/// The segment and row inside a prompt call that a passed mark falls on
/// (`prefill_metal.zig:108`-`:112`): the call's prompt spans are split by
/// `stagger::start` over `parts`, then [`marks::mark_seg`] locates `row`.
///
/// Upstream: `prefill_metal.zig:108` (`marks.markSeg(ps, n, row)`).
#[must_use]
pub fn mark_segment(at: usize, n: usize, parts: usize, row: usize) -> (usize, usize) {
    let starts: Vec<usize> = (0..parts)
        .map(|k| at + stagger::start(n, parts, k))
        .collect();
    marks::mark_seg(&starts, &[], row)
}

/// `mark`'s stream lookup gate.
///
/// Upstream: `prefill_metal.zig:120`-`:121`.
///
/// # Errors
/// [`Error::UnknownStream`] when the stream is not in the session map.
pub fn mark_check(known: bool) -> Result<(), Error> {
    if known {
        Ok(())
    } else {
        Err(Error::UnknownStream)
    }
}

/// What `finish` does to a session's MTP cursor: the last prompt row, no
/// drafted token.
///
/// Upstream: `prefill_metal.zig:140`-`:143`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpFinish {
    pub pos: usize,
    pub drafted: u32,
}

/// `finish`'s admission gates and MTP reset: the call stands at the prompt's
/// end and has normalized its recurrent/head state.
///
/// Upstream: `prefill_metal.zig:134`-`:144`.
///
/// # Errors
/// [`Error::PromptIncomplete`] when `pos != prompt_len`;
/// [`Error::PromptStateNotNormalized`] when `state != 0 || state_row != 0`.
pub fn finish_check(
    pos: usize,
    prompt_len: usize,
    state: u32,
    state_row: u32,
    has_mtp: bool,
) -> Result<Option<MtpFinish>, Error> {
    if pos != prompt_len {
        return Err(Error::PromptIncomplete);
    }
    if state != 0 || state_row != 0 {
        return Err(Error::PromptStateNotNormalized);
    }
    if has_mtp {
        let last = prompt_len.checked_sub(1).ok_or(Error::PromptIncomplete)?;
        return Ok(Some(MtpFinish {
            pos: last,
            drafted: 0,
        }));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `replay.zig:156`: chunk rows shrink only past the trained
    /// window.
    #[test]
    fn chunk_rows_shrink_only_past_the_trained_window() {
        assert_eq!(prompt::PMAX, chunk_rows(0, prompt::PMAX));
        assert_eq!(prompt::PMAX, chunk_rows(200_000, prompt::PMAX));
        assert!(chunk_rows(1_000_000, prompt::PMAX) <= 2048);
    }

    /// Port-added: the begin gates keep upstream's order and the stale-prefix
    /// restore rule matches `prefill_metal.zig:22`-`:40`.
    #[test]
    fn port_added_begin_admission_and_restore_choice_follow_prefill_metal() {
        // empty prompt refuses before the started/used checks
        assert_eq!(
            Err(Error::EmptyPrompt),
            begin_check(
                0,
                4,
                true,
                Some(PreferredSlot {
                    used: true,
                    capacity: 0
                })
            )
        );
        assert_eq!(
            Err(Error::PromptAlreadyStarted),
            begin_check(
                8,
                4,
                true,
                Some(PreferredSlot {
                    used: true,
                    capacity: 0
                })
            )
        );
        assert_eq!(
            Err(Error::NoFreeSlot),
            begin_check(
                8,
                4,
                false,
                Some(PreferredSlot {
                    used: true,
                    capacity: 1024
                })
            )
        );
        // prompt + max_new + WINDOW must fit the preferred slot exactly
        let cap = 8 + 4 + slots::WINDOW;
        assert_eq!(
            Ok(()),
            begin_check(
                8,
                4,
                false,
                Some(PreferredSlot {
                    used: false,
                    capacity: cap
                })
            )
        );
        assert_eq!(
            Err(Error::ContextFull),
            begin_check(
                8,
                4,
                false,
                Some(PreferredSlot {
                    used: false,
                    capacity: cap - 1
                })
            )
        );
        // overflow refuses ContextFull instead of trapping
        assert_eq!(
            Err(Error::ContextFull),
            begin_check(
                usize::MAX,
                4,
                false,
                Some(PreferredSlot {
                    used: false,
                    capacity: usize::MAX
                })
            )
        );
        // no preferred slot skips the slot checks
        assert_eq!(Ok(()), begin_check(1, 1, false, None));
        // restore only strictly inside both the prompt and the slot capacity
        assert_eq!(Restore::Restore(3), restore(3, 17, 1024));
        assert_eq!(Restore::Failed, restore(17, 17, 1024));
        assert_eq!(Restore::Failed, restore(18, 17, 1024));
        assert_eq!(Restore::Failed, restore(1024, 2048, 1024));
        assert_eq!(Restore::Restore(1023), restore(1023, 2048, 1024));
    }

    /// Port-added: prompt rows and chunk admission follow `prefill_metal.zig`
    /// `rows`/`chunk`, with `stagger::next` once segments are on.
    #[test]
    fn port_added_rows_and_chunk_admission_follow_prefill_metal() {
        // unsegmented: one chunk capped by min(step, left)
        assert_eq!(
            stagger::Call {
                rows: 100,
                parts: 1
            },
            rows(0, 100, 2048, false)
        );
        assert_eq!(
            stagger::Call {
                rows: 2048,
                parts: 1
            },
            rows(0, 5000, 2048, false)
        );
        // segmented: 8,192 rows from step 4,096 split into two 4,096-row parts
        assert_eq!(
            stagger::Call {
                rows: 8192,
                parts: 2
            },
            rows(0, 8192, 4096, true)
        );
        // chunk position must equal the filling cursor
        assert_eq!(
            Err(Error::PositionMismatch),
            chunk_check(5, 0, 8192, 4096, true)
        );
        assert_eq!(
            Ok(stagger::Call {
                rows: 8192,
                parts: 2
            }),
            chunk_check(0, 0, 8192, 4096, true)
        );
        assert_eq!(
            Ok(stagger::Call {
                rows: 4096,
                parts: 1
            }),
            chunk_check(0, 0, 4096, 4096, true)
        );
        // a chunk the step/segment plan cannot take in one call refuses
        assert_eq!(
            Err(Error::ChunkOutOfStep),
            chunk_check(0, 0, 4096, 1024, true)
        );
        assert_eq!(
            Err(Error::ChunkOutOfStep),
            chunk_check(0, 0, 5000, 2048, false)
        );
    }

    /// Port-added: passed marks, mark-segment placement, mark lookup and
    /// finish gates match `prefill_metal.zig:81`-`:148`.
    #[test]
    fn port_added_marks_segments_and_finish_gates_follow_prefill_metal() {
        assert_eq!(
            vec![1, 2, 3, 4],
            inside_marks(&[1, 2, 3, 4, 5, 6], 0, 13, true)
        );
        assert_eq!(vec![4, 9], inside_marks(&[4, 9], 0, 13, true));
        assert!(inside_marks(&[4, 9], 0, 13, false).is_empty());
        // marks at the call's edges are not inside it
        assert!(inside_marks(&[0, 13], 0, 13, true).is_empty());
        // a passed mark row maps to its call segment and row inside it; a row
        // exactly at the next segment's start still belongs to the prior segment
        assert_eq!((0, 4), mark_segment(0, 8192, 2, 4));
        assert_eq!((0, 4096), mark_segment(0, 8192, 2, 4096));
        assert_eq!((1, 1), mark_segment(0, 8192, 2, 4097));
        assert_eq!((1, 3), mark_segment(0, 8192, 2, 4099));
        // partial mark_segment over an unsegmented call
        assert_eq!((0, 12), mark_segment(0, 13, 1, 12));
        assert_eq!(Ok(()), mark_check(true));
        assert_eq!(Err(Error::UnknownStream), mark_check(false));
        // finish: prompt complete, recurrent/head state normalized
        assert_eq!(
            Err(Error::PromptIncomplete),
            finish_check(12, 13, 0, 0, false)
        );
        assert_eq!(
            Err(Error::PromptStateNotNormalized),
            finish_check(13, 13, 1, 0, false)
        );
        assert_eq!(
            Err(Error::PromptStateNotNormalized),
            finish_check(13, 13, 0, 1, false)
        );
        assert_eq!(Ok(None), finish_check(13, 13, 0, 0, false));
        assert_eq!(
            Ok(Some(MtpFinish {
                pos: 12,
                drafted: 0
            })),
            finish_check(13, 13, 0, 0, true)
        );
    }
}
