//! The fp16 Neural Engine prompt share is selected explicitly, only on a
//! tensor-unit GPU.
//!
//! Port of `zig/src/families/qwen27/ane_policy.zig` (39 lines).

/// The share is off unless a count is given (ane_policy.zig:3).
pub const DEFAULT_COLUMNS: u32 = 0;
/// Loading the optional fp16 share does not establish exact output identity
/// with the GPU path (ane_policy.zig:5).
pub const EXACT_OUTPUT_QUALIFIED: bool = false;
/// 32 MiB bounds four-slice 27B private overhead across 20 fresh processes and
/// the first 8K prompt (ane_policy.zig:7).
pub const BUILD_RUNTIME_OVERHEAD: Option<u64> = Some(32 << 20);

/// Why a column count is refused, the names Zig's integer parse gives
/// (ane_policy.zig:8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    InvalidCharacter,
    Overflow,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ParseError::InvalidCharacter => "InvalidCharacter",
            ParseError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for ParseError {}

/// The columns an explicit count names, or the default (ane_policy.zig:8).
///
/// # Errors
/// [`ParseError::InvalidCharacter`] for a non-digit, [`ParseError::Overflow`]
/// past u32 (a negative count included, as Zig's parse reads it).
pub fn columns(value: Option<&str>) -> Result<u32, ParseError> {
    let Some(text) = value else {
        return Ok(DEFAULT_COLUMNS);
    };
    match text.parse::<u32>() {
        Ok(n) => Ok(n),
        Err(e) => Err(match e.kind() {
            std::num::IntErrorKind::PosOverflow => ParseError::Overflow,
            _ if text.starts_with('-') => ParseError::Overflow,
            _ => ParseError::InvalidCharacter,
        }),
    }
}

/// Whether the share is asked for: a count on a tensor-unit chip
/// (ane_policy.zig:13).
pub fn requested_on_chip(n: u32, tensor_units: bool) -> bool {
    n > 0 && tensor_units
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (ane_policy.zig:17): the default is off and an explicit
    /// count selects the opt-in.
    #[test]
    fn the_default_is_off_and_a_count_selects_it() {
        assert_eq!(columns(None), Ok(0));
        assert_eq!(columns(Some("0")), Ok(0));
        assert_eq!(columns(Some("3072")), Ok(3072));
        const _: () = assert!(!EXACT_OUTPUT_QUALIFIED);
    }

    /// Upstream's walk (ane_policy.zig:27): older GPUs never request a share,
    /// and tensor units alone do not turn it on.
    #[test]
    fn older_gpus_never_request_a_share() {
        for n in [0u32, 64, 3072] {
            assert!(!requested_on_chip(n, false));
        }
        assert!(!requested_on_chip(0, true));
        assert!(requested_on_chip(3072, true));
    }

    /// Upstream's walk (ane_policy.zig:33): malformed and overflowing
    /// overrides keep refusing.
    #[test]
    fn malformed_and_overflowing_overrides_refuse() {
        assert_eq!(columns(Some("")), Err(ParseError::InvalidCharacter));
        assert_eq!(columns(Some("-1")), Err(ParseError::Overflow));
        assert_eq!(columns(Some("no")), Err(ParseError::InvalidCharacter));
        assert_eq!(columns(Some("4294967296")), Err(ParseError::Overflow));
    }

    /// Upstream's walk (ane_policy.zig:38): the measured private-overhead
    /// price is 32 MiB independent of columns.
    #[test]
    fn the_overhead_is_32_mib() {
        assert_eq!(BUILD_RUNTIME_OVERHEAD, Some(32 << 20));
    }
}
