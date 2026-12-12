//! Explicit residency policy shared by load validation and host controls.
//!
//! Port of `zig/src/metal/residency_policy.zig` (22 lines).

/// The message a bad flag reports.
///
/// Upstream: `residency_policy.zig:11  pub const invalid_flag`.
pub const INVALID_FLAG: &str =
    "GLM_RESIDENCY must be 0 or 1; unset keeps eligible Metal buffers resident by default";

/// A residency flag that is neither unset, `"0"` nor `"1"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadResidency;

impl std::fmt::Display for BadResidency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(INVALID_FLAG)
    }
}

impl std::error::Error for BadResidency {}

/// The residency flag: unset keeps eligible buffers resident, and only the
/// exact strings `"0"` and `"1"` override it.
///
/// Upstream: `residency_policy.zig:4  pub fn flag`.
///
/// # Errors
/// [`BadResidency`] for any other value.
pub fn flag(text: Option<&str>) -> Result<bool, BadResidency> {
    let value = match text {
        Some(value) => value,
        None => return Ok(true),
    };
    if value == "0" {
        return Ok(false);
    }
    if value == "1" {
        return Ok(true);
    }
    Err(BadResidency)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors residency_policy.zig:13: the unset default and the exact zero
    /// and one overrides.
    #[test]
    fn the_unset_default_and_exact_zero_and_one_overrides() {
        assert!(flag(None).expect("unset"));
        assert!(!flag(Some("0")).expect("zero"));
        assert!(flag(Some("1")).expect("one"));
    }

    /// Mirrors residency_policy.zig:19: every other flag value refuses.
    #[test]
    fn every_other_flag_value_refuses() {
        for text in ["", "00", "01", "yes", "true", "2", " 0", "1 "] {
            assert_eq!(flag(Some(text)), Err(BadResidency), "{text:?}");
        }
    }
}
