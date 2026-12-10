//! TF_LORA_ZERO_SKIP: the learned change's output kernel that skips zero xa
//! ranks, opt-in; off keeps main's dense loop.
//!
//! Port of `zig/src/families/nemotron/lora_zero_skip.zig` (11 lines). The
//! environment's boolean read is factored into [`parse`] so it is testable.

/// main's kernel: every rank's xa * b is added, so a NaN or infinite learned
/// b reaches y even where xa is 0 (lora_zero_skip.zig:3).
pub const DENSE: &str = "tf_train_lora_out";
/// Skips +-0 xa ranks: a NaN/Inf b there no longer reaches y; finite b keeps
/// dense bytes but the FMA -0.0 sign corner (lora_zero_skip.zig:5).
pub const SPARSE: &str = "tf_train_lora_out_skip";

/// The switch's name.
pub const SWITCH: &str = "TF_LORA_ZERO_SKIP";

/// A value that is neither 0 nor 1 (nor unset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadEnvironmentValue;

impl std::fmt::Display for BadEnvironmentValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadEnvironmentValue")
    }
}

impl std::error::Error for BadEnvironmentValue {}

/// The switch's value: exactly 0 or 1, default off when unset; any other
/// value refuses the load.
///
/// # Errors
/// [`BadEnvironmentValue`] for anything but 0, 1 or unset.
pub fn parse(value: Option<&str>) -> Result<bool, BadEnvironmentValue> {
    match value {
        None => Ok(false),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err(BadEnvironmentValue),
    }
}

/// The switch, read once as a model's kernels load
/// (lora_zero_skip.zig:9 on).
///
/// # Errors
/// [`BadEnvironmentValue`].
pub fn on() -> Result<bool, BadEnvironmentValue> {
    parse(std::env::var(SWITCH).ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only exact 0 and 1 are values; unset is off and anything else refuses
    /// (lora_zero_skip.zig:9).
    #[test]
    fn only_exact_zero_and_one_are_values() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some("")), Err(BadEnvironmentValue));
        assert_eq!(parse(Some("2")), Err(BadEnvironmentValue));
        assert_eq!(parse(Some("true")), Err(BadEnvironmentValue));
        // the two kernels the switch picks between
        assert_ne!(DENSE, SPARSE);
    }
}
