//! DeepSeek-V4.1's served lanes: the host pure part — the draft-source
//! descriptor over a backend `Model`.
//!
//! Port of `zig/src/families/deepseek_v41/serve_lanes.zig` (370 lines) and
//! its host test `serve_lanes.zig:364`. The lane engine, `LaneHost`, recorder,
//! calibration load and the backend `Model` hooks need the GPU/lanes crates
//! outside this workspace slice; those are documented gaps.

pub use crate::serve_engine::{Drafter, DraftSources};

/// Upstream: `serve_lanes.zig:358  fn draftSources`.
#[must_use]
pub fn draft_sources(drafter: bool, copies: bool) -> DraftSources {
    crate::serve_engine::draft_sources(drafter, copies)
}

/// The replies' share of wall time beside a prompt in steps when neither
/// `--decode-share` nor the env names one.
///
/// Upstream: `serve_lanes.zig:91  pub const steps_decode_share`.
pub const STEPS_DECODE_SHARE: f64 = 0.25;

/// The module's refusals (upstream `serve_lanes.zig:103` `BadDecodeShare`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDecodeShare,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDecodeShare => "BadDecodeShare",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::environment::Error> for Error {
    fn from(_: tensorfold_core::environment::Error) -> Self {
        Error::InvalidEnvironment
    }
}

/// Prompt steps with `decode_share` (`--decode-share`, refused outside
/// `[0, 1)`): above 0, or as `steps_from_env` says.
///
/// Upstream: `serve_lanes.zig:105  pub fn stepsFor`.
///
/// # Errors
/// [`Error::BadDecodeShare`] for a share outside `[0, 1)` and the env read's
/// refusal.
pub fn steps_for(decode_share: Option<f64>, steps_env: bool) -> Result<bool, Error> {
    if let Some(x) = decode_share {
        if !(0.0..1.0).contains(&x) {
            return Err(Error::BadDecodeShare);
        }
        if x > 0.0 {
            return Ok(true);
        }
    }
    Ok(steps_env)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `serve_lanes.zig:364 test "draft sources: DeepSeek names the
    /// loaded DSpark pass and never calls NoDraft an MTP head"`.
    #[test]
    fn serve_lanes_draft_sources_names_dspark_and_never_mtp() {
        let active = draft_sources(true, true);
        assert!(active.copies && !active.mtp());
        assert_eq!(active.drafter.as_ref().unwrap().kind, "DSpark");
        let plain = draft_sources(false, true);
        assert!(plain.copies && !plain.mtp() && plain.drafter.is_none());
    }

    /// Port-added: `--decode-share` is refused outside `[0, 1)`; zero leaves
    /// the env's choice, a positive share forces prompt steps, and
    /// `steps_decode_share` stays 0.25.
    #[test]
    fn port_added_steps_for_decode_share_bounds() {
        assert_eq!(STEPS_DECODE_SHARE, 0.25);
        assert_eq!(steps_for(Some(0.5), false), Ok(true));
        assert_eq!(steps_for(Some(0.0), false), Ok(false));
        assert_eq!(steps_for(Some(0.0), true), Ok(true));
        assert_eq!(steps_for(Some(-0.1), true), Err(Error::BadDecodeShare));
        assert_eq!(steps_for(Some(1.0), true), Err(Error::BadDecodeShare));
        assert_eq!(steps_for(None, true), Ok(true));
    }
}
