//! One completed prompt call per shared fill choice, with cursor and owned
//! resources kept across yields.
//!
//! Port of the host-pure half of `zig/src/families/flashnext/prefill.zig`
//! (226 lines): the share/beside constants, `shareOf`, `besideRows`, the
//! `Piece` split and the canonical cancellation mark. The full `step`/`lone`
//! driver over `Stream`, `Callbacks` (the backend vtable entries) and the
//! `prefill_host_test.zig` lane-host integration tests wait for the family
//! backend driver in `lanes` (documented gap).

use tensorfold_core::stagger;

/// Upstream: `prefill.zig:5  pub const decode_rows`.
pub const DECODE_ROWS: u32 = 32;
/// A step's rows beside decoders once its prompt has taken `waited_steps` of
/// them: small passes cost far more a row.
///
/// Upstream: `prefill.zig:7  pub const waited_rows`.
pub const WAITED_ROWS: u32 = 512;
/// Upstream: `prefill.zig:8  pub const waited_steps`.
pub const WAITED_STEPS: u32 = 8;
/// A reply's share beside a long prompt when nothing asks, where steps grow:
/// replies finish first, prompts keep pace.
///
/// Upstream: `prefill.zig:10  pub const decode_share`.
pub const DECODE_SHARE: f64 = 0.8;

/// The shared host's share: the flag's; `None` when the env sets its own;
/// else `decode_share`.
///
/// Upstream: `prefill.zig:13  pub fn shareOf`.
#[must_use]
pub fn share_of(flag: Option<f64>, env_set: bool) -> Option<f64> {
    match flag {
        Some(p) => Some(p),
        None if env_set => None,
        None => Some(DECODE_SHARE),
    }
}

/// Rows a prompt's `beside`th step beside decoders may take.
///
/// Upstream: `prefill.zig:18  pub fn besideRows`.
#[must_use]
pub fn beside_rows(beside: u32, grows: bool) -> u32 {
    if grows && beside > WAITED_STEPS {
        WAITED_ROWS
    } else {
        DECODE_ROWS
    }
}

/// One prompt call's span (`Piece`).
///
/// Upstream: `prefill.zig:181  pub const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub start: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub final_: bool,
}

/// The refusals of the prompt driver (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillError {
    PromptAlreadyStarted,
    PromptOutOfStep,
    ChunkOutOfStep,
    Cancelled,
    WindowOutOfStep,
}

impl std::fmt::Display for PrefillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PrefillError::PromptAlreadyStarted => "PromptAlreadyStarted",
            PrefillError::PromptOutOfStep => "PromptOutOfStep",
            PrefillError::ChunkOutOfStep => "ChunkOutOfStep",
            PrefillError::Cancelled => "Cancelled",
            PrefillError::WindowOutOfStep => "WindowOutOfStep",
        })
    }
}

impl std::error::Error for PrefillError {}

/// A nonfinal segment consumes its next-token lookahead; only the prompt's last
/// row has no head pair.
///
/// Upstream: `prefill.zig:184  pub fn piece`.
///
/// # Errors
/// [`PrefillError::ChunkOutOfStep`] for bad parts/k/rows/at bounds.
pub fn piece(
    at: usize,
    rows: usize,
    parts: usize,
    k: usize,
    prompt_len: usize,
) -> Result<Piece, PrefillError> {
    if parts == 0
        || parts > stagger::MAX
        || k >= parts
        || rows < parts
        || at >= prompt_len
        || rows > prompt_len - at
    {
        return Err(PrefillError::ChunkOutOfStep);
    }
    let begin = at + stagger::start(rows, parts, k);
    let n = stagger::rows(rows, parts, k);
    Ok(Piece {
        start: begin,
        rows: n,
        head_rows: n.min(prompt_len - 1 - begin),
        final_: begin + n == prompt_len,
    })
}

/// Retain only the completed prompt cursor while its recurrent and head state
/// still belong to this session: the canonical cut to keep, or `None`.
///
/// Upstream: `prefill.zig:154  pub fn cancel`.
#[must_use]
pub fn cancel_mark(at: u32, cached: u32, prompt_len: u32, chunks: &[u32]) -> Option<u32> {
    if at <= cached || at >= prompt_len {
        return None;
    }
    // this planned family resumes only canonical cuts
    chunks.contains(&at).then_some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `prefill.zig:193  test "flashnext prefill: prompt head pairs cover P minus one across odd seams and one-row tails"`.
    #[test]
    fn prompt_head_pairs_cover_p_minus_one_across_odd_seams_and_one_row_tails() {
        for p in [1usize, 2, 3, 17, 31, 32, 33, 65, 257, 1025] {
            for limit in [1usize, 2, 7, 16, 32, 256] {
                let mut at = 0usize;
                let mut pairs = 0usize;
                let mut final_rows = 0usize;
                while at < p {
                    let n = limit.min(p - at);
                    let parts = if n > 1 { 2 } else { 1 };
                    for k in 0..parts {
                        let span = piece(at, n, parts, k, p).unwrap();
                        for j in 0..span.head_rows {
                            assert_eq!(pairs, span.start + j);
                            assert!(span.start + j + 1 < p);
                            pairs += 1;
                        }
                        if span.final_ {
                            final_rows += 1;
                        }
                    }
                    at += n;
                }
                assert_eq!(p, pairs + 1);
                assert_eq!(1, final_rows);
            }
        }
        assert_eq!(0, piece(0, 1, 1, 0, 1).unwrap().head_rows);
        assert_eq!(Err(PrefillError::ChunkOutOfStep), piece(1, 1, 1, 0, 1));
    }

    /// Upstream: `prefill_host_test.zig:440  test "flashnext prefill: replies take the default share; the flag and the env keep their meanings"`.
    #[test]
    fn replies_take_the_default_share_the_flag_and_the_env_keep_their_meanings() {
        assert_eq!(share_of(None, false), Some(DECODE_SHARE));
        // the env's own meaning: the prompt's share
        assert_eq!(share_of(None, true), None);
        // the flag over the env, as in Share.withDecode
        assert_eq!(share_of(Some(0.25), true), Some(0.25));
        // --decode-share 0 keeps whole prompts first
        assert_eq!(share_of(Some(0.0), false), Some(0.0));
    }

    /// Upstream: `prefill_host_test.zig:427  test "flashnext prefill: a prompt's steps beside decoders grow after it has waited, only where asked"`.
    #[test]
    fn beside_rows_grow_after_waiting_only_where_asked() {
        let steps: Vec<u32> = (1..=WAITED_STEPS + 3).map(|i| beside_rows(i, true)).collect();
        for (rows, i) in steps.iter().zip(1..) {
            assert_eq!(
                *rows,
                if i > WAITED_STEPS { WAITED_ROWS } else { DECODE_ROWS }
            );
        }
        for i in 1..=WAITED_STEPS + 3 {
            assert_eq!(beside_rows(i, false), DECODE_ROWS);
        }
    }

    /// Port-added: pins the canonical-cut rule `cancel` applies (upstream
    /// `prefill.zig:154`, carrying no isolated test).
    #[test]
    fn cancellation_keeps_only_canonical_cuts_inside_the_prompt() {
        let chunks = [4u32, 8, 12];
        assert_eq!(cancel_mark(4, 0, 13, &chunks), Some(4));
        assert_eq!(cancel_mark(8, 4, 13, &chunks), Some(8));
        // a cut at or before the restored cache or at the prompt's end is dropped
        assert_eq!(cancel_mark(4, 4, 13, &chunks), None);
        assert_eq!(cancel_mark(13, 0, 13, &chunks), None);
        // a noncanonical cut is dropped
        assert_eq!(cancel_mark(5, 0, 13, &chunks), None);
    }
}
