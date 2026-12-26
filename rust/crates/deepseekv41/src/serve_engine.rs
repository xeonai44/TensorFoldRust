//! DeepSeek-V4.1's engine for the native server: the host pure part — the
//! draft-source descriptor a served engine advertises.
//!
//! Port of `zig/src/families/deepseek_v41/serve_engine.zig` (397 lines) and
//! its host test `serve_engine.zig:392`. The CUDA engine (`Served.open`,
//! `LaneHost` wiring, calibration boot, lookup planner, `Recorder`) needs the
//! GPU target and engine-api crates outside this workspace slice; those are
//! documented gaps.

/// The drafter a served engine reports in its info.
///
/// Upstream: `engine_api` `DraftSources` (`drafter` has a `kind`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Drafter {
    pub kind: &'static str,
}

/// Upstream: `engine_api` `DraftSources`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftSources {
    pub copies: bool,
    pub drafter: Option<Drafter>,
}

impl DraftSources {
    /// Upstream asserts `!active.mtp`: this backend never advertises an MTP
    /// head (the field is absent there too).
    #[must_use]
    pub fn mtp(&self) -> bool {
        false
    }
}

/// Upstream: `serve_engine.zig:386  fn draftSources`.
#[must_use]
pub fn draft_sources(dspark: bool, copies: bool) -> DraftSources {
    DraftSources {
        copies,
        drafter: if dspark {
            Some(Drafter { kind: "DSpark" })
        } else {
            None
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `serve_engine.zig:392 test "draft sources: DeepSeek names the
    /// loaded DSpark pass and never calls NoDraft an MTP head"`.
    #[test]
    fn serve_engine_draft_sources_names_dspark_and_never_mtp() {
        let active = draft_sources(true, true);
        assert!(active.copies && !active.mtp());
        assert_eq!(active.drafter.as_ref().unwrap().kind, "DSpark");
        let plain = draft_sources(false, true);
        assert!(plain.copies && !plain.mtp() && plain.drafter.is_none());
    }
}
