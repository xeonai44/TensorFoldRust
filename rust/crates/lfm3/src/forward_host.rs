//! LFM3 forward host validation: row bounds, segment cache capacity and
//! duplicate-cache checks, token rules, image/trace gates and shared-conv
//! selection.
//!
//! Port of the pure host checks at the head of
//! `zig/src/families/lfm3/forward.zig:160` (`execute`), `:132` (`project`) and
//! `:127` (`run`). Metal command encoding, kernels, buffers, projection
//! candidates and the image tower stay device-bound.

use crate::config::VOCAB;
use crate::state_host::BATCH_ROWS;

/// Upstream: `forward.zig:15  pub const Head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Last,
    All,
}

/// Upstream: `forward.zig:13  pub const Segment` (`cache` is identified on the
/// host by `cache_id`, plus its length and capacity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub rows: usize,
    pub cache_id: usize,
    pub cache_len: usize,
    pub cache_capacity: usize,
}

/// Upstream's refusal names from `forward.zig:160-177` and `:132-133`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ConflictingLfmDiagnostics,
    InvalidLfmImageSegments,
    LfmRowsExceeded,
    LfmContextFull,
    InvalidLfmSegments,
    InvalidLfmToken,
    InvalidLfmProjectionFixture,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::ConflictingLfmDiagnostics => "ConflictingLfmDiagnostics",
            Error::InvalidLfmImageSegments => "InvalidLfmImageSegments",
            Error::LfmRowsExceeded => "LfmRowsExceeded",
            Error::LfmContextFull => "LfmContextFull",
            Error::InvalidLfmSegments => "InvalidLfmSegments",
            Error::InvalidLfmToken => "InvalidLfmToken",
            Error::InvalidLfmProjectionFixture => "InvalidLfmProjectionFixture",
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
    /// More than one recorded stream prepares the shared convolution scratch.
    pub shared_conv: bool,
}

/// Check an LFM3 call (with optional images/trace/profile flags) and decide the
/// shared-conv choice.
/// Upstream: `forward.zig:160  fn execute` (host checks).
///
/// # Errors
/// The upstream refusal names for diagnostics, images, rows, context, segments
/// or tokens.
#[allow(clippy::too_many_arguments)]
pub fn check_run(
    max_rows: usize,
    segments: &[Segment],
    tokens: &[u32],
    record: bool,
    head: Head,
    images: bool,
    trace: bool,
    profile: bool,
) -> Result<RunPlan, Error> {
    if trace && profile {
        return Err(Error::ConflictingLfmDiagnostics);
    }
    if images && (record || segments.len() != 1) {
        return Err(Error::InvalidLfmImageSegments);
    }
    if tokens.is_empty() || tokens.len() > max_rows || (record && tokens.len() > BATCH_ROWS) {
        return Err(Error::LfmRowsExceeded);
    }
    let mut total = 0usize;
    for (i, seg) in segments.iter().enumerate() {
        if seg.rows == 0 || seg.rows > seg.cache_capacity.saturating_sub(seg.cache_len) {
            return Err(Error::LfmContextFull);
        }
        for prior in &segments[..i] {
            if prior.cache_id == seg.cache_id {
                return Err(Error::InvalidLfmSegments);
            }
        }
        total = total
            .checked_add(seg.rows)
            .ok_or(Error::InvalidLfmSegments)?;
    }
    if total != tokens.len()
        || (head == Head::All && total > BATCH_ROWS)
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
    Ok(RunPlan {
        total,
        shared_conv: segments.len() > 1,
    })
}

/// Check the developer projection fixture's host gate.
/// Upstream: `forward.zig:132  pub fn project`.
///
/// # Errors
/// [`Error::InvalidLfmProjectionFixture`] when profiling is active or `rows` is
/// zero or exceeds the scratch rows.
pub fn check_project(profile: bool, rows: usize, max_rows: usize) -> Result<(), Error> {
    if profile || rows == 0 || rows > max_rows {
        return Err(Error::InvalidLfmProjectionFixture);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(rows: usize, cache_id: usize, cache_len: usize, cache_capacity: usize) -> Segment {
        Segment {
            rows,
            cache_id,
            cache_len,
            cache_capacity,
        }
    }

    #[test]
    fn check_run_accepts_single_and_shared_recorded_segments_and_plans_shared_conv() {
        let single = check_run(
            32,
            &[seg(2, 0, 4, 8)],
            &[1, 2],
            false,
            Head::All,
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(
            single,
            RunPlan {
                total: 2,
                shared_conv: false
            }
        );
        let shared = check_run(
            32,
            &[seg(2, 0, 4, 8), seg(1, 1, 0, 8)],
            &[1, 2, 3],
            true,
            Head::All,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(
            shared,
            RunPlan {
                total: 3,
                shared_conv: true
            }
        );
        assert_eq!(check_project(false, 4, 16), Ok(()));
    }

    #[test]
    fn check_run_and_project_refuse_each_upstream_gate_in_order() {
        let good = [seg(2, 0, 0, 8)];
        let tokens = [1u32, 2];
        assert_eq!(
            check_run(32, &good, &tokens, false, Head::Last, false, true, true),
            Err(Error::ConflictingLfmDiagnostics)
        );
        assert_eq!(
            check_run(32, &good, &tokens, true, Head::Last, true, false, false),
            Err(Error::InvalidLfmImageSegments)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(1, 0, 0, 8), seg(1, 1, 0, 8)],
                &[1, 2],
                false,
                Head::Last,
                true,
                false,
                false
            ),
            Err(Error::InvalidLfmImageSegments)
        );
        assert_eq!(
            check_run(32, &good, &[], false, Head::Last, false, false, false),
            Err(Error::LfmRowsExceeded)
        );
        assert_eq!(
            check_run(2, &good, &[1, 2, 3], false, Head::Last, false, false, false),
            Err(Error::LfmRowsExceeded)
        );
        assert_eq!(
            check_run(
                64,
                &[seg(33, 0, 0, 64)],
                &[1; 33],
                true,
                Head::All,
                false,
                false,
                false
            ),
            Err(Error::LfmRowsExceeded)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(0, 0, 0, 8)],
                &[1],
                false,
                Head::Last,
                false,
                false,
                false
            ),
            Err(Error::LfmContextFull)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(2, 0, 7, 8)],
                &tokens,
                false,
                Head::Last,
                false,
                false,
                false
            ),
            Err(Error::LfmContextFull)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(1, 0, 0, 8), seg(1, 0, 0, 8)],
                &tokens,
                true,
                Head::All,
                false,
                false,
                false
            ),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(32, &good, &[1], false, Head::Last, false, false, false),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(
                32,
                &[seg(2, 0, 0, 8), seg(1, 1, 0, 8)],
                &[1, 2, 3],
                false,
                Head::All,
                false,
                false,
                false
            ),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(
                64,
                &[seg(33, 0, 0, 64)],
                &[1; 33],
                false,
                Head::All,
                false,
                false,
                false
            ),
            Err(Error::InvalidLfmSegments)
        );
        assert_eq!(
            check_run(
                32,
                &good,
                &[VOCAB as u32, 1],
                false,
                Head::Last,
                false,
                false,
                false
            ),
            Err(Error::InvalidLfmToken)
        );
        assert_eq!(
            check_project(true, 4, 16),
            Err(Error::InvalidLfmProjectionFixture)
        );
        assert_eq!(
            check_project(false, 0, 16),
            Err(Error::InvalidLfmProjectionFixture)
        );
        assert_eq!(
            check_project(false, 17, 16),
            Err(Error::InvalidLfmProjectionFixture)
        );
        assert_eq!(Error::InvalidLfmToken.name(), "InvalidLfmToken");
    }
}
