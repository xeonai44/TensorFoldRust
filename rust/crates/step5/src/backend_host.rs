//! Step-5's backend host checks and piece planning (non-Metal/device).
//!
//! Port of the host half of `zig/src/families/step5/backend.zig` (417 lines):
//! options and facts, prefill admission and cache budget, chunk cuts for the
//! feed loop, the image span plan and grid check, verify-window/keep/draft
//! checks, token reads, logit/argmax and the held-draft checks. Metal buffer
//! allocation, command buffers, pipeline setup, forward launches, snapshots
//! and cache residency need a device and stay gaps.

use crate::config::Config;
use crate::snapshot::{self, PROMPT_ROWS, WINDOW_ROWS};

/// The backend's host-visible refusals (the names `backend.zig` returns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    InvalidStep5Prompt,
    Step5CachesFull,
    InvalidStep5Position,
    Step5ImageGrid,
    InvalidStep5Token,
    InvalidStep5Windows,
    UnsupportedStep5Window,
    Step5DraftsNotHeld,
    UnsupportedStep5Tree,
    Step5CheckpointHasNoMtp,
    NoFirstToken,
    UnknownStep5Stream,
    SnapshotOutOfStep,
    BackendRestores,
    NoStream,
}

impl BackendError {
    /// The error's upstream name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            BackendError::InvalidStep5Prompt => "InvalidStep5Prompt",
            BackendError::Step5CachesFull => "Step5CachesFull",
            BackendError::InvalidStep5Position => "InvalidStep5Position",
            BackendError::Step5ImageGrid => "Step5ImageGrid",
            BackendError::InvalidStep5Token => "InvalidStep5Token",
            BackendError::InvalidStep5Windows => "InvalidStep5Windows",
            BackendError::UnsupportedStep5Window => "UnsupportedStep5Window",
            BackendError::Step5DraftsNotHeld => "Step5DraftsNotHeld",
            BackendError::UnsupportedStep5Tree => "UnsupportedStep5Tree",
            BackendError::Step5CheckpointHasNoMtp => "Step5CheckpointHasNoMtp",
            BackendError::NoFirstToken => "NoFirstToken",
            BackendError::UnknownStep5Stream => "UnknownStep5Stream",
            BackendError::SnapshotOutOfStep => "SnapshotOutOfStep",
            BackendError::BackendRestores => "BackendRestores",
            BackendError::NoStream => "NoStream",
        }
    }
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for BackendError {}

/// The longest context a stream may take, the streams at once and the bytes
/// every stream's caches may hold.
///
/// Upstream: `backend.zig:14  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub capacity: usize,
    pub streams: u32,
    pub budget: u64,
}

/// Drafts a window holds at most: one a MTP layer.
///
/// Upstream: `backend.zig:17  pub const max_drafts`.
pub const MAX_DRAFTS: u32 = 3;

/// The lane facts `Metal.facts` reports.
///
/// Upstream: `lanes.Model` (`backend.zig:77`-`:81`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    pub exact_width: usize,
    pub mtp: bool,
    pub speculate: bool,
    pub speculate_early: bool,
    pub drafts: u32,
    pub max_streams: u32,
    pub streams_exact: bool,
}

/// Rows are independent in every kernel of a decode window, so any width to
/// 16 gives one-row steps' bits.
///
/// Upstream: `backend.zig:77  pub fn facts`.
#[must_use]
pub fn facts(options: &Options, mtp: bool) -> Facts {
    Facts {
        exact_width: WINDOW_ROWS,
        mtp,
        speculate: mtp,
        speculate_early: false,
        drafts: if mtp { MAX_DRAFTS } else { 1 },
        max_streams: options.streams,
        streams_exact: true,
    }
}

/// What a prompt prefill reserves: the stream's cache capacity and bytes.
///
/// Upstream: `backend.zig:130`-`:168` (`prefillFn`'s admission and budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPlan {
    pub capacity: usize,
    pub need: u64,
}

/// The prefill admission checks: a non-empty prompt, room for `max_new`, a
/// capacity of `ids + max_new + 1`, no existing stream and the cache budget.
///
/// Upstream: `backend.zig:130  fn prefillFn`.
///
/// # Errors
/// [`BackendError::InvalidStep5Prompt`] or [`BackendError::Step5CachesFull`].
pub fn prefill_plan(
    c: &Config,
    ids_len: usize,
    max_new: usize,
    options: &Options,
    already_cached: bool,
    held: u64,
) -> Result<PrefillPlan, BackendError> {
    let Some(total) = ids_len.checked_add(max_new) else {
        return Err(BackendError::InvalidStep5Prompt);
    };
    if ids_len == 0 || total > options.capacity || already_cached {
        return Err(BackendError::InvalidStep5Prompt);
    }
    let capacity = total
        .checked_add(1)
        .ok_or(BackendError::InvalidStep5Prompt)?;
    let need = snapshot::cache_bytes(c, capacity) as u64;
    if held.saturating_add(need) > options.budget {
        return Err(BackendError::Step5CachesFull);
    }
    Ok(PrefillPlan { capacity, need })
}

/// One chunk of the feed loop.
///
/// Upstream: `backend.zig:104`-`:126` (`feed`'s while body).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedChunk {
    /// Chunk end relative to the ids slice.
    pub end: usize,
    /// Rows in the chunk, `end - at`.
    pub n: usize,
    /// Whether the chunk takes the prompt scratch (`n > window_rows`).
    pub prompt: bool,
    /// Rows whose next token is known (`n`, or `n - 1` at the end of `ids`).
    pub known: usize,
}

/// The feed loop's next chunk: `prompt_rows` at most, cut at a stream chunk or
/// kept mark strictly inside `[base + at, base + end)`.
///
/// Upstream: `backend.zig:100  fn feed`.
#[must_use]
pub fn feed_chunk(
    ids_len: usize,
    at: usize,
    base: usize,
    chunks: &[u32],
    marks: &[u32],
) -> FeedChunk {
    let mut end = ids_len.min(at.saturating_add(PROMPT_ROWS));
    let base_at = base.saturating_add(at);
    for &x in chunks.iter().chain(marks.iter()) {
        let x = x as usize;
        let base_end = base.saturating_add(end);
        if x > base_at && x < base_end {
            end = x.saturating_sub(base);
        }
    }
    let n = end.saturating_sub(at);
    let prompt = n > WINDOW_ROWS;
    let known = if end < ids_len {
        n
    } else {
        n.saturating_sub(1)
    };
    FeedChunk {
        end,
        n,
        prompt,
        known,
    }
}

/// One image's host metadata for the tower span plan (`lanes.Stream.Image`).
///
/// Upstream: `core/lanes/stream.zig:104  pub const Image` (the geometry fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePiece {
    pub at: u32,
    pub tokens: u32,
    pub gh: u32,
    pub gw: u32,
}

/// One image's place in the tower rows buffer: its prompt position `at`, token
/// rows `n` (0 when restored) and byte offset `off` into the rows buffer.
///
/// Upstream: `backend.zig:171  fn encodeImages` (`fwd.Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub at: usize,
    pub n: usize,
    pub off: usize,
}

/// The image spans and the total token rows their buffer holds.
///
/// Upstream: `backend.zig:171`-`:204` (`encodeImages` host plan).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub total: usize,
    pub spans: Vec<ImageSpan>,
}

/// The tower's rows for every image piece past `from`, as spans over their
/// placeholders; a restored piece has `n = 0` and offset 0.
///
/// Upstream: `backend.zig:171  fn encodeImages`.
///
/// # Errors
/// [`BackendError::Step5ImageGrid`] when an active image is not square or its
/// token count is not the two-conv merge grid's `g2 * g2`. Labelled safe
/// guard: a zero side refuses here instead of underflowing the grid formula.
pub fn plan_images(
    images: &[ImagePiece],
    from: usize,
    hidden: usize,
) -> Result<ImagePlan, BackendError> {
    let mut total: usize = 0;
    for im in images {
        let end = (im.at as usize).saturating_add(im.tokens as usize);
        if end > from {
            total = total.saturating_add(im.tokens as usize);
        }
    }
    let mut spans = Vec::with_capacity(images.len());
    let mut off: usize = 0;
    for im in images {
        let at = im.at as usize;
        let tokens = im.tokens as usize;
        if at.saturating_add(tokens) <= from {
            spans.push(ImageSpan { at, n: 0, off: 0 });
            continue;
        }
        if im.gh == 0 || im.gw == 0 {
            return Err(BackendError::Step5ImageGrid);
        }
        let g2 = ((im.gh - 1) / 2 + 1 - 1) / 2 + 1;
        if im.gh != im.gw || im.tokens != g2 * g2 {
            return Err(BackendError::Step5ImageGrid);
        }
        spans.push(ImageSpan {
            at,
            n: tokens,
            off: off * hidden * 2,
        });
        off = off.saturating_add(tokens);
    }
    Ok(ImagePlan { total, spans })
}

/// One row's grammar mask slice, or empty when the window's masks are short.
///
/// Upstream: `backend.zig:295`.
#[must_use]
pub fn row_mask(masks: &[u32], row: usize, words: usize) -> &[u32] {
    let Some(start) = row.checked_mul(words) else {
        return &[];
    };
    let Some(end) = start.checked_add(words) else {
        return &[];
    };
    let Some(need) = (row + 1).checked_mul(words) else {
        return &[];
    };
    if masks.len() >= need {
        &masks[start..end]
    } else {
        &[]
    }
}

/// One verify window's host-visible fields (`lanes.backend.Window`).
///
/// Upstream: `core/lanes/backend.zig:12  pub const Window`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowCheck<'a> {
    pub held: u32,
    pub tokens_len: usize,
    pub parents: Option<&'a [i32]>,
    pub positions: &'a [u64],
    pub sampled_len: usize,
    pub drafts_len: usize,
}

/// The stream cache fields the verify check reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheCheck {
    pub len: usize,
    pub nheld: usize,
}

/// Windows and results must have the same length.
///
/// Upstream: `backend.zig:277`.
///
/// # Errors
/// [`BackendError::InvalidStep5Windows`].
pub fn check_verify_counts(windows_len: usize, outs_len: usize) -> Result<(), BackendError> {
    if windows_len != outs_len {
        return Err(BackendError::InvalidStep5Windows);
    }
    Ok(())
}

/// One window's verify checks; returns the window's row count.
///
/// Upstream: `backend.zig:278`-`:288`.
///
/// # Errors
/// [`BackendError::UnsupportedStep5Window`],
/// [`BackendError::Step5DraftsNotHeld`] or
/// [`BackendError::InvalidStep5Position`].
pub fn check_verify_window(w: &WindowCheck<'_>, cache: &CacheCheck) -> Result<usize, BackendError> {
    let rows = 1 + w.held as usize + w.tokens_len;
    if rows > WINDOW_ROWS
        || w.parents.is_some()
        || w.sampled_len != rows
        || w.drafts_len + 1 != rows
    {
        return Err(BackendError::UnsupportedStep5Window);
    }
    if w.held as usize > cache.nheld {
        return Err(BackendError::Step5DraftsNotHeld);
    }
    for (r, &p) in w.positions.iter().enumerate() {
        if p != (cache.len + r + 1) as u64 {
            return Err(BackendError::InvalidStep5Position);
        }
    }
    Ok(rows)
}

/// A keep path must be the identity chain inside the window and cache; returns
/// the cache's new length.
///
/// Upstream: `backend.zig:304`-`:312` (`keepFn`).
///
/// # Errors
/// [`BackendError::UnsupportedStep5Tree`] or
/// [`BackendError::UnsupportedStep5Window`].
pub fn check_keep(
    cache_len: usize,
    window_rows: usize,
    path: &[u32],
) -> Result<usize, BackendError> {
    for (i, &r) in path.iter().enumerate() {
        if r as usize != i {
            return Err(BackendError::UnsupportedStep5Tree);
        }
    }
    if path.is_empty() || path.len() > window_rows || window_rows > cache_len {
        return Err(BackendError::UnsupportedStep5Window);
    }
    Ok(cache_len - window_rows + path.len())
}

/// A token to feed: a handle the backend drew, or a host value.
///
/// Upstream: `core/lanes/backend.zig:9  pub const Feed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    Handle(u64),
    Value(u32),
}

/// What a draft request's host resolution gives the forward.
///
/// Upstream: `backend.zig:315`-`:356` (`draftFn`'s input resolution).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftPlan {
    pub kept: usize,
    pub follow: Vec<u32>,
    pub first: usize,
    pub depth: u32,
}

/// The draft request outcome: skipped (checkpoint has no MTP, depth 0) or its
/// resolved layer-0 inputs and depth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftOutcome {
    Skip,
    Plan(DraftPlan),
}

/// Resolve one draft request's inputs: row identity for a kept verify, the
/// follow token from the last follow entry, or the first token; clamp the
/// depth to `max_drafts` and compute the first kept row's position.
///
/// Upstream: `backend.zig:319`-`:356` (`draftFn`).
///
/// # Errors
/// [`BackendError::Step5CheckpointHasNoMtp`],
/// [`BackendError::UnsupportedStep5Tree`],
/// [`BackendError::UnsupportedStep5Window`] or
/// [`BackendError::NoFirstToken`]. Labelled safe guard: a handle past `u32`
/// and a position before `1 + kept` refuse as `UnsupportedStep5Window`
/// instead of truncating/underflowing.
pub fn draft_plan(
    mtp: u32,
    rows: Option<&[u32]>,
    follow: &[u32],
    first: Option<Feed>,
    position: u64,
    depth: u32,
) -> Result<DraftOutcome, BackendError> {
    if mtp == 0 {
        if depth != 0 {
            return Err(BackendError::Step5CheckpointHasNoMtp);
        }
        return Ok(DraftOutcome::Skip);
    }
    let (kept, out) = if let Some(rows) = rows {
        let kept = rows.len();
        for (i, &x) in rows.iter().enumerate() {
            if x as usize != i {
                return Err(BackendError::UnsupportedStep5Tree);
            }
        }
        if kept == 0 || kept > WINDOW_ROWS || follow.len() < kept {
            return Err(BackendError::UnsupportedStep5Window);
        }
        (kept, follow[..kept].to_vec())
    } else if !follow.is_empty() {
        (1, vec![follow[follow.len() - 1]])
    } else {
        let f = first.ok_or(BackendError::NoFirstToken)?;
        let v = match f {
            Feed::Value(v) => v,
            Feed::Handle(h) => {
                u32::try_from(h).map_err(|_| BackendError::UnsupportedStep5Window)?
            }
        };
        (1, vec![v])
    };
    let first = position
        .checked_sub(1)
        .and_then(|x| x.checked_sub(kept as u64))
        .ok_or(BackendError::UnsupportedStep5Window)?;
    let first = usize::try_from(first).map_err(|_| BackendError::UnsupportedStep5Window)?;
    Ok(DraftOutcome::Plan(DraftPlan {
        kept,
        follow: out,
        first,
        depth: depth.min(MAX_DRAFTS),
    }))
}

/// The held-draft output must fit in what the cache holds.
///
/// Upstream: `backend.zig:361`-`:365`.
///
/// # Errors
/// [`BackendError::Step5DraftsNotHeld`].
pub fn check_held(out_len: usize, nheld: usize) -> Result<(), BackendError> {
    if out_len > nheld {
        return Err(BackendError::Step5DraftsNotHeld);
    }
    Ok(())
}

/// A handle is a vocabulary token.
///
/// Upstream: `backend.zig:267`-`:270` (`readFn`).
///
/// # Errors
/// [`BackendError::InvalidStep5Token`] when `handle >= vocab`.
pub fn read_token(handle: u64, vocab: u32) -> Result<u32, BackendError> {
    if handle >= u64::from(vocab) {
        return Err(BackendError::InvalidStep5Token);
    }
    Ok(handle as u32)
}

/// The bf16 logit word widened to f32 (`word << 16` bits).
///
/// Upstream: `backend.zig:407  fn logit`.
#[must_use]
pub fn logit(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}

/// The greedy argmax over bf16 logit words (first on a tie).
///
/// Upstream: `backend.zig:411  fn argmax`.
#[must_use]
pub fn argmax(l: &[u16]) -> usize {
    let mut best: usize = 0;
    for (i, &w) in l.iter().enumerate() {
        if logit(w) > logit(l[best]) {
            best = i;
        }
    }
    best
}

/// Bytes in GiB.
///
/// Upstream: `backend.zig:403  fn gib`.
#[must_use]
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(capacity: usize, budget: u64) -> Options {
        Options {
            capacity,
            streams: 4,
            budget,
        }
    }

    /// Port-added: facts follow `backend.zig:77`-`:81` (MTP on/off, three
    /// drafts against one).
    #[test]
    fn port_added_facts_follow_mtp_presence() {
        let o = options(8192, 1 << 30);
        let no = facts(&o, false);
        assert_eq!(
            no,
            Facts {
                exact_width: WINDOW_ROWS,
                mtp: false,
                speculate: false,
                speculate_early: false,
                drafts: 1,
                max_streams: 4,
                streams_exact: true,
            }
        );
        let yes = facts(&o, true);
        assert!(yes.mtp && yes.speculate && !yes.speculate_early);
        assert_eq!(yes.drafts, MAX_DRAFTS);
        assert_eq!(MAX_DRAFTS, 3);
    }

    /// Port-added: prefill admission refuses empty/too-long/cached prompts,
    /// reserves `ids + max_new + 1`, and compares the cache bytes to the budget
    /// (`backend.zig:130`-`:168`).
    #[test]
    fn port_added_prefill_plan_checks_prompt_capacity_and_budget() {
        let c = Config::default();
        let cap = 256usize;
        let max_new = 8usize;
        let ids = 16usize;
        let o = options(cap, u64::MAX);
        let plan = prefill_plan(&c, ids, max_new, &o, false, 0).expect("admitted");
        assert_eq!(plan.capacity, ids + max_new + 1);
        assert_eq!(plan.need, snapshot::cache_bytes(&c, plan.capacity) as u64);
        assert_eq!(
            prefill_plan(&c, 0, max_new, &o, false, 0),
            Err(BackendError::InvalidStep5Prompt)
        );
        assert_eq!(
            prefill_plan(&c, cap, 1, &o, false, 0),
            Err(BackendError::InvalidStep5Prompt)
        );
        // upstream checks ids + max_new > capacity, so equality passes
        assert!(prefill_plan(&c, cap - max_new, max_new, &o, false, 0).is_ok());
        assert_eq!(
            prefill_plan(&c, ids, max_new, &o, true, 0),
            Err(BackendError::InvalidStep5Prompt)
        );
        let tight = options(cap, plan.need - 1);
        assert_eq!(
            prefill_plan(&c, ids, max_new, &tight, false, 0),
            Err(BackendError::Step5CachesFull)
        );
        let exact = options(cap, plan.need);
        assert!(prefill_plan(&c, ids, max_new, &exact, false, 0).is_ok());
        assert_eq!(
            prefill_plan(&c, ids, max_new, &exact, false, 1),
            Err(BackendError::Step5CachesFull)
        );
    }

    /// Port-added: the feed loop cuts at chunks and kept marks in the stream's
    /// absolute positions, chooses the prompt scratch past `window_rows`, and
    /// drops `known` by one at the end of the prompt (`backend.zig:100`-`:126`).
    #[test]
    fn port_added_feed_chunk_cuts_at_chunks_marks_and_prompt_end() {
        let whole = feed_chunk(5000, 0, 0, &[], &[]);
        assert_eq!(
            whole,
            FeedChunk {
                end: PROMPT_ROWS,
                n: PROMPT_ROWS,
                prompt: true,
                known: PROMPT_ROWS,
            }
        );
        let tail = feed_chunk(5000, 4990, 0, &[], &[]);
        assert_eq!(tail.n, 10);
        assert_eq!(tail.known, 9);
        assert!(!tail.prompt);
        // chunks are processed first, then marks, against the changing end
        let cut = feed_chunk(5000, 0, 0, &[100, 300], &[200, 1000]);
        assert_eq!(cut.end, 100);
        assert_eq!(cut.n, 100);
        assert!(cut.prompt);
        let mark = feed_chunk(5000, 0, 0, &[], &[17]);
        assert_eq!(
            (mark.end, mark.n, mark.prompt, mark.known),
            (17, 17, true, 17)
        );
        let window = feed_chunk(5000, 0, 0, &[], &[5]);
        assert_eq!((window.n, window.prompt), (5, false));
        // base is the cache length; a mark at stream position 1100 cuts at 100
        let stream_cut = feed_chunk(5000, 0, 1000, &[1100], &[]);
        assert_eq!(
            (stream_cut.end, stream_cut.n, stream_cut.known),
            (100, 100, 100)
        );
        // cuts before base + at or past the current end do not cut
        let ignore = feed_chunk(5000, 50, 1000, &[1040, 5000], &[]);
        assert_eq!(ignore.end, 50 + PROMPT_ROWS);
    }

    /// Port-added: the image span plan keeps restored pieces at zero rows,
    /// validates the two-conv grid, and offsets active spans by hidden bf16
    /// bytes (`backend.zig:171`-`:204`).
    #[test]
    fn port_added_image_plan_restores_and_offsets_spans() {
        assert_eq!(
            plan_images(&[], 0, 4096),
            Ok(ImagePlan {
                total: 0,
                spans: Vec::new()
            })
        );
        let images = [
            ImagePiece {
                at: 0,
                tokens: 1,
                gh: 4,
                gw: 4,
            },
            ImagePiece {
                at: 10,
                tokens: 4,
                gh: 8,
                gw: 8,
            },
            ImagePiece {
                at: 20,
                tokens: 4,
                gh: 8,
                gw: 8,
            },
        ];
        let plan = plan_images(&images, 5, 4096).expect("valid grids");
        assert_eq!(plan.total, 8);
        assert_eq!(
            plan.spans,
            vec![
                ImageSpan {
                    at: 0,
                    n: 0,
                    off: 0
                },
                ImageSpan {
                    at: 10,
                    n: 4,
                    off: 0
                },
                ImageSpan {
                    at: 20,
                    n: 4,
                    off: 4 * 4096 * 2
                },
            ]
        );
        let from_zero = plan_images(&images, 0, 4096).expect("valid grids");
        assert_eq!(from_zero.total, 9);
        assert_eq!(from_zero.spans[0].n, 1);
        assert_eq!(from_zero.spans[1].off, 4096 * 2);
        let bad_square = [ImagePiece {
            at: 0,
            tokens: 4,
            gh: 8,
            gw: 9,
        }];
        assert_eq!(
            plan_images(&bad_square, 0, 4096),
            Err(BackendError::Step5ImageGrid)
        );
        let bad_tokens = [ImagePiece {
            at: 0,
            tokens: 3,
            gh: 8,
            gw: 8,
        }];
        assert_eq!(
            plan_images(&bad_tokens, 0, 4096),
            Err(BackendError::Step5ImageGrid)
        );
        let zero_side = [ImagePiece {
            at: 0,
            tokens: 1,
            gh: 0,
            gw: 0,
        }];
        assert_eq!(
            plan_images(&zero_side, 0, 4096),
            Err(BackendError::Step5ImageGrid)
        );
    }

    /// Port-added: verify counts/windows, keep paths, held outputs, token reads
    /// and row masks follow `backend.zig:267`-`:365`.
    #[test]
    fn port_added_verify_keep_held_and_read_checks() {
        assert_eq!(check_verify_counts(2, 2), Ok(()));
        assert_eq!(
            check_verify_counts(2, 1),
            Err(BackendError::InvalidStep5Windows)
        );
        let cache = CacheCheck { len: 5, nheld: 2 };
        let positions = [6u64, 7, 8, 9];
        let mut w = WindowCheck {
            held: 1,
            tokens_len: 2,
            parents: None,
            positions: &positions,
            sampled_len: 4,
            drafts_len: 3,
        };
        assert_eq!(check_verify_window(&w, &cache), Ok(4));
        let some_parents = [-1i32, 0, 1, 2];
        w.parents = Some(&some_parents);
        assert_eq!(
            check_verify_window(&w, &cache),
            Err(BackendError::UnsupportedStep5Window)
        );
        w.parents = None;
        w.sampled_len = 3;
        assert_eq!(
            check_verify_window(&w, &cache),
            Err(BackendError::UnsupportedStep5Window)
        );
        w.sampled_len = 4;
        w.held = 3;
        w.tokens_len = 1;
        w.sampled_len = 5;
        w.drafts_len = 4;
        assert_eq!(
            check_verify_window(&w, &cache),
            Err(BackendError::Step5DraftsNotHeld)
        );
        w.held = 1;
        w.tokens_len = 2;
        w.sampled_len = 4;
        w.drafts_len = 3;
        let bad_positions = [6u64, 8, 8, 9];
        w.positions = &bad_positions;
        assert_eq!(
            check_verify_window(&w, &cache),
            Err(BackendError::InvalidStep5Position)
        );
        let over = [1u32; WINDOW_ROWS + 1];
        let mut huge = w;
        huge.positions = &positions;
        huge.held = 1;
        huge.tokens_len = WINDOW_ROWS - 1;
        huge.sampled_len = WINDOW_ROWS + 1;
        huge.drafts_len = WINDOW_ROWS;
        assert_eq!(over.len(), WINDOW_ROWS + 1);
        assert_eq!(
            check_verify_window(&huge, &cache),
            Err(BackendError::UnsupportedStep5Window)
        );
        assert_eq!(check_keep(10, 4, &[0, 1]), Ok(8));
        assert_eq!(check_keep(10, 4, &[0]), Ok(7));
        assert_eq!(
            check_keep(10, 4, &[1]),
            Err(BackendError::UnsupportedStep5Tree)
        );
        assert_eq!(
            check_keep(10, 4, &[]),
            Err(BackendError::UnsupportedStep5Window)
        );
        assert_eq!(
            check_keep(10, 4, &[0, 1, 2, 3, 4]),
            Err(BackendError::UnsupportedStep5Window)
        );
        assert_eq!(
            check_keep(3, 4, &[0]),
            Err(BackendError::UnsupportedStep5Window)
        );
        assert_eq!(check_held(2, 2), Ok(()));
        assert_eq!(check_held(3, 2), Err(BackendError::Step5DraftsNotHeld));
        assert_eq!(read_token(10, 17), Ok(10));
        assert_eq!(read_token(17, 17), Err(BackendError::InvalidStep5Token));
        let masks = [1u32, 2, 3, 4, 5, 6];
        assert_eq!(row_mask(&masks, 0, 3), &[1, 2, 3]);
        assert_eq!(row_mask(&masks, 1, 3), &[4, 5, 6]);
        assert_eq!(row_mask(&masks, 2, 3), &[] as &[u32]);
        assert_eq!(row_mask(&masks, 1, 0), &[] as &[u32]);
    }

    /// Port-added: draft input resolution follows `backend.zig:315`-`:356`
    /// (no-MTP skip/refusal, kept verify rows, chain follow, first token,
    /// depth clamp and the first-row position).
    #[test]
    fn port_added_draft_plan_resolves_inputs_and_refuses_bad_trees() {
        assert_eq!(draft_plan(0, None, &[], None, 0, 0), Ok(DraftOutcome::Skip));
        assert_eq!(
            draft_plan(0, None, &[], None, 0, 1),
            Err(BackendError::Step5CheckpointHasNoMtp)
        );
        let plan = draft_plan(2, Some(&[0, 1]), &[5, 6, 7], None, 10, 7).expect("kept rows");
        assert_eq!(
            plan,
            DraftOutcome::Plan(DraftPlan {
                kept: 2,
                follow: vec![5, 6],
                first: 7,
                depth: 3,
            })
        );
        assert_eq!(
            draft_plan(2, Some(&[0, 2]), &[5], None, 10, 1),
            Err(BackendError::UnsupportedStep5Tree)
        );
        assert_eq!(
            draft_plan(2, Some(&[0, 1]), &[5], None, 10, 1),
            Err(BackendError::UnsupportedStep5Window)
        );
        assert_eq!(
            draft_plan(2, Some(&[]), &[5], None, 10, 1),
            Err(BackendError::UnsupportedStep5Window)
        );
        let long: Vec<u32> = (0..=(WINDOW_ROWS as u32)).collect();
        assert_eq!(
            draft_plan(2, Some(&long), &[5], None, 40, 1),
            Err(BackendError::UnsupportedStep5Window)
        );
        let chain =
            draft_plan(2, None, &[9, 8], Some(Feed::Value(4)), 10, 2).expect("last follow token");
        assert_eq!(
            chain,
            DraftOutcome::Plan(DraftPlan {
                kept: 1,
                follow: vec![8],
                first: 8,
                depth: 2,
            })
        );
        let value = draft_plan(2, None, &[], Some(Feed::Value(4)), 2, 1).expect("value");
        assert_eq!(
            value,
            DraftOutcome::Plan(DraftPlan {
                kept: 1,
                follow: vec![4],
                first: 0,
                depth: 1,
            })
        );
        let handle = draft_plan(2, None, &[], Some(Feed::Handle(7)), 2, 1).expect("handle");
        assert_eq!(
            handle,
            DraftOutcome::Plan(DraftPlan {
                kept: 1,
                follow: vec![7],
                first: 0,
                depth: 1,
            })
        );
        assert_eq!(
            draft_plan(2, None, &[], None, 2, 1),
            Err(BackendError::NoFirstToken)
        );
        assert_eq!(
            draft_plan(2, None, &[], Some(Feed::Handle(u64::MAX)), 2, 1),
            Err(BackendError::UnsupportedStep5Window)
        );
        assert_eq!(
            draft_plan(2, None, &[], Some(Feed::Value(4)), 1, 1),
            Err(BackendError::UnsupportedStep5Window)
        );
    }

    /// Port-added: bf16 logit widening, greedy argmax, GiB formatting and the
    /// error names follow `backend.zig:403`-`:417`.
    #[test]
    fn port_added_logits_argmax_gib_and_error_names() {
        assert_eq!(logit(0x3f80), 1.0);
        assert_eq!(logit(0), 0.0);
        assert_eq!(argmax(&[0x3f80, 0x4000, 0x4000, 0x3f00]), 1);
        assert_eq!(argmax(&[]), 0);
        assert_eq!(gib(1 << 30), 1.0);
        assert_eq!(gib(4096 << 20), 4.0);
        assert_eq!(BackendError::Step5ImageGrid.name(), "Step5ImageGrid");
        assert_eq!(
            BackendError::InvalidStep5Prompt.to_string(),
            "InvalidStep5Prompt"
        );
    }
}
