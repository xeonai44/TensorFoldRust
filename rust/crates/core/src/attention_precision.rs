//! Source selection for the shared M5 attention product; other kernels
//! retain their own rounding policy.
//!
//! Port of `zig/src/core/attention_precision.zig` (63 lines).

use std::fmt;

/// The environment variable that opts in.
///
/// Upstream: `attention_precision.zig:4  pub const env`.
pub const ENV: &str = "TF_ATTENTION_PV_FP32";

/// The define prepended to the source when the mode is on.
///
/// Upstream: `attention_precision.zig:5  pub const define`.
pub const DEFINE: &str = "#define TF_ATTN_PV_FP32 1\n";

/// The value is neither 0 nor 1.
///
/// Upstream: `attention_precision.zig`'s `error.AttentionPrecisionValue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPrecisionValue;

impl fmt::Display for AttentionPrecisionValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("attention precision value")
    }
}

impl std::error::Error for AttentionPrecisionValue {}

/// Only an explicit 1 enables the mode; an unset or zero value keeps the
/// existing product.
///
/// Upstream: `attention_precision.zig:8  pub fn parse`.
///
/// # Errors
/// [`AttentionPrecisionValue`] for any other text.
pub fn parse(value: Option<&str>) -> Result<bool, AttentionPrecisionValue> {
    let Some(text) = value else { return Ok(false) };
    match text {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(AttentionPrecisionValue),
    }
}

/// Read while building the engine's libraries, before serving begins.
///
/// Upstream: `attention_precision.zig:16  pub fn requested`.
///
/// # Errors
/// [`AttentionPrecisionValue`] for any other text.
pub fn requested() -> Result<bool, AttentionPrecisionValue> {
    parse(std::env::var(ENV).ok().as_deref())
}

/// Expand fragments with an explicit mode, so contracts never inherit a
/// caller's environment.
///
/// Upstream: `attention_precision.zig:21  pub fn source`. The port takes
/// and returns UTF-8 text where upstream works in bytes.
pub fn source(units: bool, text: &str, header: &str, full: bool) -> String {
    let body = text.replace("#include \"../nax.h\"", header);
    let head = if !units {
        "#define TF_SIMD_FRAGS 1\n"
    } else if full {
        DEFINE
    } else {
        ""
    };
    let mut out = String::with_capacity(head.len() + body.len());
    out.push_str(head);
    out.push_str(&body);
    out
}

/// Keep the default identity and separate opt-in states even when a short
/// calibration probe misses the difference.
///
/// Upstream: `attention_precision.zig:29  pub fn hashMode`.
pub fn hash_mode(h: &mut crate::wyhash::Wyhash, full: bool) {
    if full {
        h.update(b"attention-pv-fp32-v1");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wyhash::Wyhash;

    /// Upstream: `attention_precision.zig:35  test "attention precision:
    /// unset and zero preserve the default; only one opts in"`.
    #[test]
    fn unset_and_zero_preserve_the_default() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("0")), Ok(false));
        assert_eq!(parse(Some("1")), Ok(true));
        for v in ["", "true", "01", "-1", "2"] {
            assert_eq!(parse(Some(v)), Err(AttentionPrecisionValue), "{v:?}");
        }
    }

    /// Upstream: `attention_precision.zig:43  test "attention precision:
    /// source modes and the older-chip source are explicit"`.
    #[test]
    fn source_modes_and_the_older_chip_source_are_explicit() {
        let text = "#include \"../nax.h\"\nBODY";
        let off = source(true, text, "HEADER", false);
        let on = source(true, text, "HEADER", true);
        let old = source(false, text, "HEADER", true);
        assert_eq!(off, "HEADER\nBODY");
        assert_eq!(on, format!("{DEFINE}HEADER\nBODY"));
        assert_eq!(old, "#define TF_SIMD_FRAGS 1\nHEADER\nBODY");
    }

    /// Upstream: `attention_precision.zig:55  test "attention precision:
    /// kept-state identity separates the mode without moving the default"`.
    #[test]
    fn kept_state_identity_separates_the_mode() {
        let mut base = Wyhash::init(17);
        base.update(b"checkpoint");
        let mut off = base.clone();
        hash_mode(&mut off, false);
        let mut on = base.clone();
        hash_mode(&mut on, true);
        assert_eq!(base.final_(), off.final_());
        assert_ne!(on.final_(), off.final_());
    }
}
