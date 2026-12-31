//! LFM2-MoE forward host validation and round planning.
//!
//! Port of the pure host checks and prompt/plan choice at the head of
//! `zig/src/families/lfm2_moe/forward.zig:121` (`run`): row bounds, each
//! segment's cache capacity, token count/head/single-segment rules, vocabulary
//! bounds and the tile-row prompt choice. Metal command encoding, kernels and
//! buffers stay device-bound.

use crate::config::{self, VOCAB};
use crate::segments;

/// Rows from which a call takes the tiles (the twin's bits, each weight read
/// once for every row).
/// Upstream: `forward.zig:14  const tile_rows`.
pub const TILE_ROWS: usize = 33;

/// Upstream: `forward.zig:10  pub const Head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Last,
    All,
}

/// Upstream: `forward.zig:11  pub const Segment` (`cache` replaced by the
/// cache's length/capacity host fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub rows: usize,
    pub cache_len: usize,
    pub cache_capacity: usize,
}

/// Upstream's refusal names from `forward.zig:121-137`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LfmRowsExceeded,
    LfmContextFull,
    InvalidLfmSegments,
    InvalidLfmToken,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::LfmRowsExceeded => "LfmRowsExceeded",
            Error::LfmContextFull => "LfmContextFull",
            Error::InvalidLfmSegments => "InvalidLfmSegments",
            Error::InvalidLfmToken => "InvalidLfmToken",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// What the forward's host checks decide before the device launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunPlan {
    pub total: usize,
    /// Prompt calls and windows of `TILE_ROWS` or more take the tiles.
    pub prompt: bool,
    /// A recorded window of more than one stream runs the shared kernel plan.
    pub batched: bool,
}

/// Check a call and choose its prompt/batched plan.
/// Upstream: `forward.zig:121  pub fn run` (host checks and `plan`).
///
/// # Errors
/// The upstream refusal names for rows, context, segments or tokens.
pub fn check_run(
    max_rows: usize,
    segments: &[Segment],
    tokens: &[u32],
    record: bool,
    head: Head,
) -> Result<RunPlan, Error> {
    if tokens.is_empty()
        || tokens.len() > max_rows
        || (record && tokens.len() > crate::state::BATCH_ROWS)
    {
        return Err(Error::LfmRowsExceeded);
    }
    let mut total = 0usize;
    for seg in segments {
        if seg.rows == 0 || seg.rows > seg.cache_capacity.saturating_sub(seg.cache_len) {
            return Err(Error::LfmContextFull);
        }
        total = total
            .checked_add(seg.rows)
            .ok_or(Error::InvalidLfmSegments)?;
    }
    if total != tokens.len()
        || (head == Head::All && total > crate::state::BATCH_ROWS)
        || (!record && segments.len() != 1)
    {
        return Err(Error::InvalidLfmSegments);
    }
    let vocab = u32::try_from(VOCAB).map_err(|_| Error::InvalidLfmToken)?;
    for &id in tokens {
        if id >= vocab {
            return Err(Error::InvalidLfmToken);
        }
    }
    let prompt = (!record && head == Head::Last) || total >= TILE_ROWS;
    Ok(RunPlan {
        total,
        prompt,
        batched: segments::batched(record, segments.len()),
    })
}

/// The model's vocabulary bound checked by `check_run` (kept alongside the
/// forward constants for host callers).
pub const VOCABULARY: usize = config::VOCAB;

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(rows: usize, cache_len: usize, cache_capacity: usize) -> Segment {
        Segment {
            rows,
            cache_len,
            cache_capacity,
        }
    }

    #[test]
    fn check_run_accepts_a_single_prompt_or_decode_segment_and_plans_the_tile_rule() {
        let tokens = [1u32, 2, 3];
        let prompt = check_run(8, &[seg(3, 0, 64)], &tokens, false, Head::Last).unwrap();
        assert_eq!(
            prompt,
            RunPlan {
                total: 3,
                prompt: true,
                batched: false
            }
        );
        let decode = check_run(32, &[seg(1, 63, 64)], &[7], false, Head::All).unwrap();
        assert_eq!(
            decode,
            RunPlan {
                total: 1,
                prompt: false,
                batched: false
            }
        );
        let wide = vec![4u32; TILE_ROWS];
        let tile = check_run(
            TILE_ROWS,
            &[seg(TILE_ROWS, 0, 64)],
            &wide,
            false,
            Head::Last,
        )
        .unwrap();
        assert!(tile.prompt && !tile.batched);
        assert_eq!(tile.total, TILE_ROWS);

        let batched = check_run(
            32,
            &[seg(2, 4, 8), seg(1, 0, 8)],
            &[1, 2, 3],
            true,
            Head::All,
        )
        .unwrap();
        assert!(batched.batched && !batched.prompt);
        assert_eq!(batched.total, 3);
    }

    #[test]
    fn check_run_refuses_rows_context_segments_and_tokens_in_upstream_order() {
        assert_eq!(
            check_run(4, &[seg(1, 0, 4)], &[], false, Head::Last),
            Err(Error::LfmRowsExceeded)
        );
        assert_eq!(
            check_run(4, &[seg(1, 0, 4)], &[1, 2, 3, 4, 5], false, Head::Last),
            Err(Error::LfmRowsExceeded)
        );
        assert_eq!(
            check_run(64, &[seg(33, 0, 64)], &[1; 33], true, Head::All),
            Err(Error::LfmRowsExceeded)
        );
        assert_eq!(
            check_run(32, &[seg(0, 0, 4)], &[1], false, Head::Last),
            Err(Error::LfmContextFull)
        );
        assert_eq!(
            check_run(32, &[seg(3, 63, 64)], &[1, 2, 3], false, Head::Last),
            Err(Error::LfmContextFull)
        );
        assert_eq!(
            check_run(32, &[seg(3, 0, 64)], &[1, 2], false, Head::Last),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(2, 0, 64), seg(1, 0, 64)],
                &[1, 2, 3],
                false,
                Head::All
            ),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(64, &[seg(33, 0, 64)], &[1; 33], false, Head::All),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(1, 0, 64)],
                &[config::VOCAB as u32],
                false,
                Head::Last
            ),
            Err(Error::InvalidLfmToken)
        );
        assert_eq!(Error::LfmRowsExceeded.name(), "LfmRowsExceeded");
        assert_eq!(VOCABULARY, 128_000);
    }
}
