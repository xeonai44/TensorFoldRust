//! The fp16 Neural Engine prompt share is selected explicitly, on any
//! chip whose ANE answers.
//!
//! Port of `zig/src/families/flashnext/ane_policy.zig` (67 lines, std
//! only). The share owns whole 64-column groups of the shared expert's
//! gate/up and leaves the GPU a compilable tail; only an explicit opt-in
//! loads it.

/// The default: no share (upstream ane_policy.zig:3 default_columns).
pub const DEFAULT_COLUMNS: u32 = 0;

/// Loading the optional fp16 share does not establish exact output
/// identity with the GPU path.
pub const EXACT_OUTPUT_QUALIFIED: bool = false;

/// 32 MiB stays the measured bound; this family's programs hold no more
/// and it remains a safe price.
pub const BUILD_RUNTIME_OVERHEAD: Option<u64> = Some(32 << 20);

/// The columns override's refusals (upstream's error set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnePolicyError {
    /// the override is not decimal (the empty text included)
    InvalidCharacter,
    /// the override does not fit u32 (a negative sign included)
    Overflow,
    /// the count is zero, the whole width, unaligned, or leaves an
    /// unaligned tail
    BadAneColumns,
}

impl std::fmt::Display for AnePolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AnePolicyError::InvalidCharacter => "InvalidCharacter",
            AnePolicyError::Overflow => "Overflow",
            AnePolicyError::BadAneColumns => "BadAneColumns",
        })
    }
}

impl std::error::Error for AnePolicyError {}

/// The share owns whole 64-column groups of the shared expert's gate/up
/// and leaves the GPU a compilable tail (upstream ane_policy.zig:10
/// requested).
pub fn requested(n: u32, intermediate: usize) -> bool {
    if n == 0 || n as usize >= intermediate || n % 64 != 0 {
        return false;
    }
    (intermediate - n as usize) % 64 == 0
}

/// The --ane-columns override parsed and checked (upstream
/// ane_policy.zig:15 columns). The parser is Zig's `parseInt(u32, ..)`
/// shaped: an empty text or a bad digit is InvalidCharacter, and any
/// out-of-range value (a leading minus included) is Overflow.
pub fn columns(value: Option<&str>, intermediate: usize) -> Result<u32, AnePolicyError> {
    let n = match value {
        Some(text) => parse_u32(text)?,
        None => DEFAULT_COLUMNS,
    };
    if n != 0 && !requested(n, intermediate) {
        return Err(AnePolicyError::BadAneColumns);
    }
    Ok(n)
}

/// Zig's `std.fmt.parseInt(u32, text, 10)` over the port's refusals: the
/// sign parsed then range-checked, so "-1" is Overflow where Rust's own
/// parser would say InvalidDigit.
fn parse_u32(text: &str) -> Result<u32, AnePolicyError> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    if digits.is_empty() {
        return Err(AnePolicyError::InvalidCharacter);
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(AnePolicyError::InvalidCharacter);
    }
    let magnitude = digits
        .parse::<u32>()
        .map_err(|_| AnePolicyError::Overflow)?;
    if text.starts_with('-') {
        // a negative into an unsigned: parsed, then out of range
        return Err(AnePolicyError::Overflow);
    }
    Ok(magnitude)
}

/// Only explicit opt-in columns, stock weights, no requested
/// tensor-parallel peer and an available ANE load the share (upstream
/// ane_policy.zig:22 shouldLoad).
pub fn should_load(n: u32, xpack: bool, tp_requested: bool, ane_available: bool) -> bool {
    n != 0 && !xpack && !tp_requested && ane_available
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_off_and_an_explicit_column_count_selects_the_opt_in() {
        // upstream ane_policy.zig:26's test
        assert_eq!(DEFAULT_COLUMNS, 0);
        assert_eq!(columns(None, 640), Ok(0));
        assert_eq!(columns(Some("0"), 640), Ok(0));
        assert_eq!(columns(Some("384"), 640), Ok(384));
        assert_eq!(columns(None, 512), Ok(0));
        assert_eq!(columns(Some("0"), 512), Ok(0));
        assert_eq!(columns(Some("256"), 512), Ok(256));
        assert!(!requested(0, 640));
        assert!(requested(384, 640));
        assert!(!requested(0, 512));
        assert!(requested(256, 512));
        assert!(!should_load(0, false, false, true));
        assert!(!should_load(384, true, false, true));
        assert!(!should_load(384, false, true, true));
        assert!(!should_load(384, false, false, false));
        assert!(should_load(384, false, false, true));
        // the share is not output-identical to the GPU path (upstream pins it)
        const { assert!(!EXACT_OUTPUT_QUALIFIED) };
    }

    #[test]
    fn malformed_oversized_and_off_pipeline_overrides_keep_refusing() {
        // upstream ane_policy.zig:46's test
        assert_eq!(columns(Some(""), 640), Err(AnePolicyError::InvalidCharacter));
        assert_eq!(columns(Some("-1"), 640), Err(AnePolicyError::Overflow));
        assert_eq!(columns(Some("no"), 640), Err(AnePolicyError::InvalidCharacter));
        assert_eq!(columns(Some("4294967296"), 640), Err(AnePolicyError::Overflow));
        assert_eq!(columns(Some("12"), 640), Err(AnePolicyError::BadAneColumns));
        assert_eq!(columns(Some("640"), 640), Err(AnePolicyError::BadAneColumns));
        assert_eq!(columns(Some("704"), 640), Err(AnePolicyError::BadAneColumns));
        assert_eq!(columns(Some("512"), 512), Err(AnePolicyError::BadAneColumns));
    }

    // upstream's third test greps engine_load.zig's source for the
    // shouldLoad call's argument order; the port's serve wiring for the
    // ANE share rides the Metal host tranche, so there is no Rust call
    // site to pin yet (recorded in the map).
}
