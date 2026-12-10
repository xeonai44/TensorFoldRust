//! Qwen3.5 message-start resume decision; contract pinned by
//! native/cuda_snaps.zig's requestStepFor.
//!
//! Port of `zig/src/families/qwen3_5/cuda_request_starts.zig` (11 lines).

/// Starts stay opt-in; only an explicit 1 turns them on.
pub const DEFAULT_ON: bool = false;
pub const SWITCH_NAME: &str = "TF_QWEN_REQUEST_STARTS";

/// The decision over the switch's value (none: unset), exactly "1" on.
pub fn on_with(value: Option<&str>) -> bool {
    match value {
        Some(v) => v == "1",
        None => DEFAULT_ON,
    }
}

/// Whether message-start prompt cuts are on: the profile's value for the
/// switch.
pub fn on() -> bool {
    on_with(tensorfold_core::profile::lookup(SWITCH_NAME).as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only an explicit "1" turns the starts on; unset is the default off and
    /// any other value stays off (cuda_request_starts.zig:5).
    #[test]
    fn only_an_explicit_one_turns_the_starts_on() {
        assert_eq!(on_with(None), DEFAULT_ON);
        assert!(on_with(Some("1")));
        for off in ["0", "true", "", "2"] {
            assert!(!on_with(Some(off)), "{off}");
        }
        // the switch is a registered profile name
        assert_eq!(
            tensorfold_core::profile::registered(SWITCH_NAME),
            Some(tensorfold_core::profile::Switch::TfQwenRequestStarts)
        );
        // the live read is the environment's, no value asserted
        let _ = on();
    }
}
