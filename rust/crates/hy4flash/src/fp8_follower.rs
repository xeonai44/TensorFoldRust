//! Follower-rank (`rank > 0`) `PlanLink` replay loop for Hy4-flash TP
//! serving: host frame-shape refusals.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/follower.zig` (264 lines). The loop itself
//! is CUDA/PlanLink device glue (`cuda_tp`, `snap`, `batch`, `media` are
//! group A); the three host-side frame validations are complete.

use crate::fp8_dfly::MAX_REQS;

/// The follower's host refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotFollower,
    NotPaged,
    BadPlan,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotFollower => "NotFollower",
            Error::NotPaged => "NotPaged",
            Error::BadPlan => "BadPlan",
        })
    }
}

impl std::error::Error for Error {}

/// The `loop` entry's follower check (`follower.zig:15`).
///
/// # Errors
/// [`Error::NotFollower`] when this rank holds no `tp_sess`.
pub fn require_follower(has_tp_session: bool) -> Result<(), Error> {
    if has_tp_session {
        Ok(())
    } else {
        Err(Error::NotFollower)
    }
}

/// `map_pages` requires an engine paged store and `4 + n` frame words
/// (`follower.zig:46-52`).
///
/// # Errors
/// [`Error::NotPaged`] or [`Error::BadPlan`].
pub fn check_map_pages(paged: bool, msg_len: usize, n: usize) -> Result<(), Error> {
    if !paged {
        return Err(Error::NotPaged);
    }
    if msg_len < 4 + n {
        return Err(Error::BadPlan);
    }
    Ok(())
}

/// `draft_round` requires `1..=max_reqs` items and `3 + 4 * batch_n` frame
/// words (`follower.zig:71-74`).
///
/// # Errors
/// [`Error::BadPlan`].
pub fn check_draft_round(batch_n: usize, msg_len: usize) -> Result<(), Error> {
    if batch_n == 0 || batch_n > MAX_REQS || msg_len < 3 + batch_n * 4 {
        return Err(Error::BadPlan);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from `follower.zig:262` "cuda_follower declarations compile on
    /// host": the host-side frame refusals of the device loop are pinned here;
    /// the `PlanLink` replay loop itself is documented as a device gap.
    #[test]
    fn cuda_follower_host_frame_refusals_compile() {
        require_follower(true).expect("follower");
        assert_eq!(require_follower(false), Err(Error::NotFollower));
        check_map_pages(true, 6, 2).expect("map");
        assert_eq!(check_map_pages(false, 6, 2), Err(Error::NotPaged));
        assert_eq!(check_map_pages(true, 5, 2), Err(Error::BadPlan));
        check_draft_round(1, 7).expect("draft");
        check_draft_round(MAX_REQS, 3 + 4 * MAX_REQS).expect("full draft");
        assert_eq!(check_draft_round(0, 3), Err(Error::BadPlan));
        assert_eq!(check_draft_round(MAX_REQS + 1, 200), Err(Error::BadPlan));
        assert_eq!(check_draft_round(2, 10), Err(Error::BadPlan));
    }
}
