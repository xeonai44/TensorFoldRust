//! TF_FLASHNEXT_FUSED_SPLIT: wide split-K lane calls on the fused form, the
//! cluster's bits; only CUDA has that form.
//!
//! Port of `zig/src/families/flashnext/fused_split.zig` (53 lines): the pure
//! setting parser, threshold and refusal. The upstream test's source-wiring
//! walks over `cuda_prompt.zig`, `engine_load.zig` and `hip/load.zig` are not
//! ported (the Rust backends have no fused split-K form wired here).

use tensorfold_core::environment;
use tensorfold_core::environment_read;

const NAME: &str = "TF_FLASHNEXT_FUSED_SPLIT";

/// The narrowest call, in output columns, that takes the fused form when the
/// setting is on.
///
/// Upstream: `fused_split.zig:8  pub const min_columns`.
pub const MIN_COLUMNS: usize = 2048;

/// The setting's text as its reader takes it: unset or blank is off, anything
/// malformed is refused by name.
///
/// Upstream: `fused_split.zig:11  pub fn parse`.
///
/// # Errors
/// [`environment::Error`] for malformed text.
pub fn parse(raw: Option<&str>) -> Result<bool, environment::Error> {
    environment_read::value::<bool>(NAME, raw, false)
}

/// The setting from the process environment (upstream `fused_split.zig:15  on`).
///
/// # Errors
/// [`environment::Error`] for malformed text.
pub fn on() -> Result<bool, environment::Error> {
    environment_read::read::<bool>(NAME, false)
}

/// The Flash Next CUDA lane's threshold: [`MIN_COLUMNS`] when on, 0 (never)
/// when off.
///
/// Upstream: `fused_split.zig:20  pub fn columns`.
#[must_use]
pub fn columns(enabled: bool) -> usize {
    if enabled { MIN_COLUMNS } else { 0 }
}

/// A backend with no fused split-K form stops the start on 1 rather than
/// running its lane calls as before.
///
/// Upstream: `fused_split.zig:25  pub fn refuse`.
///
/// # Errors
/// [`environment::Error`] when `enabled`.
pub fn refuse(backend: &str, enabled: bool) -> Result<(), environment::Error> {
    if !enabled {
        return Ok(());
    }
    let _ = backend;
    Err(environment::Error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors fused_split.zig:31.
    #[test]
    fn unset_and_blank_read_off_0_and_1_read_as_themselves_and_other_text_is_refused() {
        for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
            assert!(!parse(raw).unwrap());
        }
        assert!(!parse(Some("0")).unwrap());
        assert!(parse(Some("1")).unwrap());
        for raw in ["2", "yes", "on", "true", "00", "1 "] {
            assert_eq!(Err(environment::Error), parse(Some(raw)));
        }
    }

    /// Mirrors fused_split.zig:38 (the source-wiring half is a documented gap).
    #[test]
    fn off_leaves_the_lanes_threshold_at_0_so_every_lane_call_keeps_mains_kernel() {
        assert_eq!(0, columns(false));
        assert_eq!(MIN_COLUMNS, columns(true));
    }

    /// Mirrors fused_split.zig:45 (the loader wiring checks are a documented gap).
    #[test]
    fn metal_and_hip_stop_the_start_on_1_and_keep_0() {
        assert_eq!(Err(environment::Error), refuse("Metal", true));
        assert_eq!(Ok(()), refuse("HIP", false));
    }
}
