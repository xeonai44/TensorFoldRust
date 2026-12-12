//! Load-time opt-in for unqualified root/context copies; suffix copies keep
//! the existing lane facts.
//!
//! Port of `zig/src/cuda/priority_copies.zig` (27 lines).

/// A copy-priority value that is neither unset, `"0"` nor `"1"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadCopyPolicy;

impl std::fmt::Display for BadCopyPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bad copy policy")
    }
}

impl std::error::Error for BadCopyPolicy {}

/// Whether priority copies are enabled: unset and `"0"` are off, `"1"`
/// follows the serving drafts switch, and anything else refuses.
///
/// Upstream: `priority_copies.zig:4  pub fn enabled`.
///
/// # Errors
/// [`BadCopyPolicy`] for any other value.
pub fn enabled(drafts: bool, value: Option<&str>) -> Result<bool, BadCopyPolicy> {
    let Some(v) = value else {
        return Ok(false);
    };
    match v {
        "0" => Ok(false),
        "1" => Ok(drafts),
        _ => Err(BadCopyPolicy),
    }
}

/// The variable `name`'s value through [`enabled`], printing upstream's error
/// line on a bad policy.
///
/// Upstream: `priority_copies.zig:11  pub fn read`.
///
/// # Errors
/// [`BadCopyPolicy`] for any other value.
pub fn read(name: &str, drafts: bool) -> Result<bool, BadCopyPolicy> {
    let value = std::env::var(name).ok();
    enabled(drafts, value.as_deref()).inspect_err(|_| {
        eprintln!("{name}: expected 0 or 1 for verified root/context copies");
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors priority_copies.zig:19: the priority policy defaults off and
    /// respects the serving drafts switch.
    #[test]
    fn priority_policy_defaults_off_and_respects_the_drafts_switch() {
        for drafts in [false, true] {
            assert_eq!(enabled(drafts, None), Ok(false));
            assert_eq!(enabled(drafts, Some("0")), Ok(false));
            assert_eq!(enabled(drafts, Some("1")), Ok(drafts));
            for bad in ["", "2", "true", "-1", "1 "] {
                assert_eq!(enabled(drafts, Some(bad)), Err(BadCopyPolicy), "{bad:?}");
            }
        }
    }

    /// The unset variable reads as the default; no walk upstream.
    #[test]
    fn an_unset_variable_reads_as_off() {
        assert_eq!(
            read("TF_PRIORITY_COPIES_SURELY_UNSET_FOR_THE_TEST", true),
            Ok(false)
        );
    }
}
