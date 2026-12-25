//! Qwen4's MTP head as a lane-core Drafter. It only proposes: the target verifies every draft at full precision.
//!
//! Port of the host-visible policy of `zig/src/families/qwen4/mtp_drafter.zig`
//! (406 lines): its constants, facts, load row sizing, absorb batching and
//! hold/readout limits. The device `Drafter` wiring itself needs the Qwen4
//! engine/model/gpu_ops (not in this crate's host slice); the pure decisions
//! below mirror the upstream lines and carry port-added labels.

/// The most draft depth a hold proposes (mtp_drafter.zig:25 max_depth).
pub const MAX_DEPTH: u32 = 15;
/// The default's prompt pass: rows of the target's ring a head pass reads at once.
/// (mtp_drafter.zig:27 prompt_rows).
pub const PROMPT_ROWS: usize = 128;
/// The drafter's kind string the lane core reports (mtp_drafter.zig:113).
pub const KIND: &str = "Qwen4 MTP head";
/// The drafter's fixed step cost in milliseconds (mtp_drafter.zig facts).
pub const STEP_MS: u32 = 2;

/// The drafter's refusals from the upstream module (error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Qwen4ForeignStream,
    Qwen4TreeUnsupported,
    Qwen4FeatureRows,
    Qwen4DraftRowGap,
    Qwen4NoDraftRow,
    Qwen4FewerDrafts,
    Qwen4PathDoesNotFit,
    Qwen4ResidualMissing,
    Qwen4LayerKind,
    Qwen4PleMissing,
    Qwen4ProjectionRole,
    Qwen4ProjectionShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Qwen4ForeignStream => "Qwen4ForeignStream",
            Error::Qwen4TreeUnsupported => "Qwen4TreeUnsupported",
            Error::Qwen4FeatureRows => "Qwen4FeatureRows",
            Error::Qwen4DraftRowGap => "Qwen4DraftRowGap",
            Error::Qwen4NoDraftRow => "Qwen4NoDraftRow",
            Error::Qwen4FewerDrafts => "Qwen4FewerDrafts",
            Error::Qwen4PathDoesNotFit => "Qwen4PathDoesNotFit",
            Error::Qwen4ResidualMissing => "Qwen4ResidualMissing",
            Error::Qwen4LayerKind => "Qwen4LayerKind",
            Error::Qwen4PleMissing => "Qwen4PleMissing",
            Error::Qwen4ProjectionRole => "Qwen4ProjectionRole",
            Error::Qwen4ProjectionShape => "Qwen4ProjectionShape",
        })
    }
}

impl std::error::Error for Error {}

/// What the lane core reads from this drafter (upstream's `dr.Facts` subset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    pub depth: u32,
    pub step_ms: u32,
    pub stream_bytes: u64,
    pub shared_heads: bool,
}

impl Facts {
    /// Upstream: `mtp_drafter.zig:128  fn facts`.
    pub fn of(depth: u32, stream_bytes: u64, lone_only: bool) -> Facts {
        Facts {
            depth,
            step_ms: STEP_MS,
            stream_bytes,
            shared_heads: !lone_only,
        }
    }
}

/// The head's absorb rows for a target's window and capacity (mtp_drafter.zig:65).
pub fn load_rows(window: usize, absorb_rows: usize, capacity: usize) -> usize {
    window.max(absorb_rows.min(PROMPT_ROWS).min(capacity))
}

/// The refusal of `load` when a kept ring cannot hold the selected rows.
/// Upstream: `mtp_drafter.zig:66  if (rows > e.o.window and e.features) return error.Qwen4FeatureRows`.
pub fn check_load_rows(rows: usize, window: usize, features: bool) -> Result<(), Error> {
    if rows > window && features {
        return Err(Error::Qwen4FeatureRows);
    }
    Ok(())
}

/// Whether a prompt-feature item waits in the batched absorb path.
/// Upstream: `mtp_drafter.zig:160  const batched = d.absorb_rows > d.e.o.window and item.prompt and item.propose and n <= d.e.o.window`.
pub fn batched(
    absorb_rows: usize,
    window: usize,
    prompt: bool,
    propose: bool,
    n: usize,
) -> bool {
    absorb_rows > window && prompt && propose && n <= window
}

/// Whether pending rows flush before absorbing `n` rows at `item_start`.
/// Upstream: `mtp_drafter.zig:161  if (pend.rows > 0 and (...)) try d.flush`.
pub fn flush_before(
    pending_rows: usize,
    pending_at: usize,
    item_start: usize,
    n: usize,
    absorb_rows: usize,
    batched_item: bool,
) -> bool {
    pending_rows > 0
        && (!batched_item
            || item_start != pending_at + pending_rows
            || pending_rows + n > absorb_rows)
}

/// Whether pending rows flush right after appending `n` rows.
/// Upstream: `mtp_drafter.zig:165  if (pend.rows == d.absorb_rows or item.start + n + 1 >= item.stream.prompt_len) try d.flush`.
pub fn flush_after(
    pending_rows: usize,
    item_start: usize,
    n: usize,
    absorb_rows: usize,
    prompt_len: usize,
) -> bool {
    pending_rows == absorb_rows || item_start + n + 1 >= prompt_len
}

/// Rows a lone-only shared round keeps before the skipped rows: `min(start - shift, pos)`.
/// Upstream: `mtp_drafter.zig:171  const kept = @min(item.start - lane.shift, lane.state.pos)`.
pub fn lone_kept_rows(start: u64, shift: u64, state_pos: usize) -> usize {
    (start.saturating_sub(shift) as usize).min(state_pos)
}

/// The window-sized passes a long absorb takes.
/// Upstream: `mtp_drafter.zig:183-190  const most = ...; while (at < n) take = @min(n - at, most)`.
pub fn absorb_passes(n: usize, window: usize, absorb_rows: usize, prompt: bool, propose: bool) -> usize {
    if n == 0 {
        return 0;
    }
    let most = if prompt && propose { absorb_rows } else { window };
    n.div_ceil(most)
}

/// The depth a hold proposes, capped at [`MAX_DEPTH`].
/// Upstream: `mtp_drafter.zig:201  const depth = @min(item.depth, max_depth)`.
pub fn hold_depth(requested: u32) -> u32 {
    requested.min(MAX_DEPTH)
}

/// Whether a stream's held list has enough drafts for an output length.
/// Upstream: `mtp_drafter.zig:209  if (o.len > x.lane.count) return error.Qwen4FewerDrafts`.
pub fn check_held(out_len: usize, count: u32) -> Result<(), Error> {
    if out_len > count as usize {
        return Err(Error::Qwen4FewerDrafts);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_rows_and_features_limit_follow_the_upstream_formula() {
        // port-added: covers mtp_drafter.zig:65-67
        assert_eq!(24, load_rows(8, 24, 64));
        assert_eq!(8, load_rows(8, 24, 8));
        assert_eq!(128, load_rows(8, 999, 4096));
        assert_eq!(64, load_rows(8, 128, 64));
        assert_eq!(Ok(()), check_load_rows(8, 8, true));
        assert_eq!(
            Err(Error::Qwen4FeatureRows),
            check_load_rows(9, 8, true)
        );
        assert_eq!(Ok(()), check_load_rows(9, 8, false));
    }

    #[test]
    fn facts_report_depth_step_bytes_and_lone_only_shared_heads() {
        // port-added: covers mtp_drafter.zig:128 facts
        let lone = Facts::of(4, 4096, true);
        assert_eq!(4, lone.depth);
        assert_eq!(2, lone.step_ms);
        assert_eq!(4096, lone.stream_bytes);
        assert!(!lone.shared_heads);
        assert!(Facts::of(4, 1, false).shared_heads);
        assert_eq!("Qwen4 MTP head", KIND);
    }

    #[test]
    fn absorb_batching_flushes_on_contiguity_cap_and_prompt_end() {
        // port-added: covers mtp_drafter.zig:160-165
        assert!(batched(24, 8, true, true, 8));
        assert!(!batched(8, 8, true, true, 8)); // absorb_rows must exceed the window
        assert!(!batched(24, 8, true, false, 8));
        assert!(!batched(24, 8, true, true, 9));
        assert!(!flush_before(0, 0, 0, 2, 24, true));
        assert!(flush_before(3, 0, 4, 2, 24, true)); // gap
        assert!(flush_before(23, 0, 23, 2, 24, true)); // past cap
        assert!(!flush_before(2, 0, 2, 2, 24, true));
        assert!(flush_before(2, 0, 2, 2, 24, false)); // unbatched always flushes pending
        assert!(flush_after(24, 0, 4, 24, 100));
        assert!(flush_after(2, 9, 1, 24, 11)); // start + n + 1 == prompt_len
        assert!(!flush_after(2, 1, 1, 24, 100));
        assert_eq!(0, absorb_passes(0, 8, 24, true, true));
        assert_eq!(1, absorb_passes(24, 8, 24, true, true));
        assert_eq!(2, absorb_passes(25, 8, 24, true, true));
        assert_eq!(3, absorb_passes(23, 8, 24, false, true));
        assert_eq!(3, absorb_passes(23, 8, 24, true, false));
    }

    #[test]
    fn lone_kept_rows_hold_depth_and_fewer_drafts_match_upstream() {
        // port-added: covers mtp_drafter.zig:171,201,209
        assert_eq!(8, lone_kept_rows(10, 2, 8));
        assert_eq!(5, lone_kept_rows(10, 2, 5));
        assert_eq!(0, lone_kept_rows(1, 4, 5));
        assert_eq!(15, hold_depth(15));
        assert_eq!(15, hold_depth(20));
        assert_eq!(3, hold_depth(3));
        assert_eq!(Ok(()), check_held(3, 3));
        assert_eq!(Err(Error::Qwen4FewerDrafts), check_held(4, 3));
    }
}
