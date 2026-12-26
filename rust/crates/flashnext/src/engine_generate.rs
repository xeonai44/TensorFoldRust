//! Flash Next engine prompt passes and served decode rounds.
//!
//! Port of `zig/src/families/flashnext/engine_generate.zig` (557 lines): the
//! pure decode-plan policy that upstream's tests exercise. The prompt pass,
//! served rounds, handoff and TP synchronisation live in the port's
//! `engine.rs` and the fabric tranche, so upstream's full device flow is a
//! documented gap here.

/// The decode plan's host policy (upstream `engine_generate.zig:37  DecodePlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub adaptive: bool,
    pub arm: usize,
    pub depth: Option<usize>,
    pub started: u64,
}

impl DecodePlan {
    /// Upstream: `engine_generate.zig:43  fn adapts`.
    #[must_use]
    pub fn adapts(
        requested: Option<usize>,
        handoff: bool,
        pooled: bool,
        tree: bool,
        gate: bool,
        max_tokens: usize,
    ) -> bool {
        requested.is_none() && !handoff && pooled && !tree && !gate && max_tokens >= 32
    }

    /// Upstream: `engine_generate.zig:59  fn promptKeys`.
    #[must_use]
    pub fn prompt_keys(
        &self,
        retain: bool,
        from: usize,
        marks: usize,
        paired: bool,
    ) -> bool {
        self.depth != Some(0) || retain || from != 0 || marks != 0 || paired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors engine_generate.zig:534.
    #[test]
    fn fsr_native_prompt_mtp_keys_are_retained_for_reusable_and_drafted_requests() {
        let plain = DecodePlan {
            adaptive: true,
            arm: 0,
            depth: Some(0),
            started: 0,
        };
        assert!(!plain.prompt_keys(false, 0, 0, false));
        assert!(plain.prompt_keys(true, 0, 0, false));
        assert!(plain.prompt_keys(false, 128, 0, false));
        assert!(plain.prompt_keys(false, 0, 1, false));
        assert!(plain.prompt_keys(false, 0, 0, true));
        let head = DecodePlan {
            adaptive: true,
            arm: 1,
            depth: Some(1),
            started: 0,
        };
        let automatic = DecodePlan {
            adaptive: true,
            arm: 2,
            depth: None,
            started: 0,
        };
        assert!(head.prompt_keys(false, 0, 0, false));
        assert!(automatic.prompt_keys(false, 0, 0, false));
    }

    /// Mirrors engine_generate.zig:547.
    #[test]
    fn fsr_native_ssd_depth_adapts_only_for_unconstrained_pooled_replies_of_32_tokens_or_more() {
        let adapts = DecodePlan::adapts;
        assert!(adapts(None, false, true, false, false, 32));
        assert!(!adapts(None, false, true, false, false, 31));
        assert!(!adapts(Some(0), false, true, false, false, 32));
        assert!(!adapts(Some(2), false, true, false, false, 4096));
        assert!(!adapts(None, true, true, false, false, 32));
        assert!(!adapts(None, false, false, false, false, 32));
        assert!(!adapts(None, false, true, true, false, 32));
        assert!(!adapts(None, false, true, false, true, 32));
    }
}
