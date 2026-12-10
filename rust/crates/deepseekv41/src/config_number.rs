//! The config's numeric text read as Python's int would: a JSON number or a
//! string, sign and exponent included, the fractional digits discarded only
//! when they are zero.
//!
//! Port of `families/deepseek_v41/config_number.zig` (62 lines).

use serde_json::Value;

/// Why a config number is refused (the parser's own set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    InvalidCharacter,
    InvalidNumber,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::InvalidCharacter => "InvalidCharacter",
            Error::InvalidNumber => "InvalidNumber",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// The value's numeric text: a JSON number's or a string's
/// (config_number.zig:3 numberText). A number's text is rendered (serde_json
/// keeps no original spelling).
///
/// # Errors
/// [`Error::BadConfig`] for any other JSON value.
pub fn number_text(v: &Value) -> Result<std::borrow::Cow<'_, str>, Error> {
    match v {
        Value::Number(n) => Ok(std::borrow::Cow::Owned(n.to_string())),
        Value::String(s) => Ok(std::borrow::Cow::Borrowed(s)),
        _ => Err(Error::BadConfig),
    }
}

/// The text as an unsigned integer of `T`, exponent and dot allowed, a
/// negative nonzero value or an overflow refused (config_number.zig:8
/// unsigned).
///
/// # Errors
/// An empty or non-numeric text, a nonzero discarded fraction, a negative
/// value or one past the type's maximum.
pub fn unsigned<T: TryFrom<u64>>(value: &Value) -> Result<T, Error> {
    let text = number_text(value)?;
    let text: &str = &text;
    if text.is_empty() {
        return Err(Error::InvalidCharacter);
    }
    // a plain decimal integer parses directly (Zig's parseInt(T, text, 10))
    if let Ok(n) = text.parse::<u64>() {
        return T::try_from(n).map_err(|_| Error::Overflow);
    }
    let bytes = text.as_bytes();
    let negative = bytes[0] == b'-';
    let mut start: usize = 0;
    if negative || bytes[0] == b'+' {
        start = 1;
    }
    let exp_pos = text[start..]
        .find(['e', 'E'])
        .map(|i| i + start)
        .unwrap_or(text.len());
    let exponent: i64 = if exp_pos < text.len() {
        i64::from(
            text[exp_pos + 1..]
                .parse::<i32>()
                .map_err(|_| Error::InvalidCharacter)?,
        )
    } else {
        0
    };
    let mut digits: usize = 0;
    let mut fractional: usize = 0;
    let mut dot = false;
    let mut nonzero = false;
    for ch in text[start..exp_pos].bytes() {
        if ch == b'.' && !dot {
            dot = true;
            continue;
        }
        if !ch.is_ascii_digit() {
            return Err(Error::InvalidCharacter);
        }
        digits += 1;
        if dot {
            fractional += 1;
        }
        nonzero = nonzero || ch != b'0';
    }
    if digits == 0 {
        return Err(Error::InvalidCharacter);
    }
    if !nonzero {
        return T::try_from(0u64).map_err(|_| Error::Overflow);
    }
    if negative {
        return Err(Error::Overflow);
    }
    let scale = exponent - fractional as i64;
    let discarded: usize = if scale < 0 { (-scale) as usize } else { 0 };
    if discarded >= digits {
        return Err(Error::InvalidNumber);
    }
    let kept = digits - discarded;
    let mut n: u64 = 0;
    let mut index: usize = 0;
    for ch in text[start..exp_pos].bytes() {
        if ch == b'.' {
            continue;
        }
        if index < kept {
            let digit = u64::from(ch - b'0');
            n = n
                .checked_mul(10)
                .and_then(|n| n.checked_add(digit))
                .ok_or(Error::Overflow)?;
        } else if ch != b'0' {
            return Err(Error::InvalidNumber);
        }
        index += 1;
    }
    // any nonzero ordinary integer overflows after at most 20 decimal shifts
    if scale > 20 {
        return Err(Error::Overflow);
    }
    let mut shift: i64 = 0;
    while shift < scale {
        n = n.checked_mul(10).ok_or(Error::Overflow)?;
        shift += 1;
    }
    T::try_from(n).map_err(|_| Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Exponents and dots scale the text, zero fractions vanish, a nonzero
    /// discarded one or a negative value refuses, and the type's maximum
    /// bounds it (config_number.zig:8).
    #[test]
    fn the_numeric_text_reads_as_pythons_int() {
        assert_eq!(unsigned::<u32>(&json!(280)), Ok(280));
        assert_eq!(unsigned::<u32>(&json!("280")), Ok(280));
        assert_eq!(unsigned::<u32>(&json!("1e3")), Ok(1000));
        assert_eq!(unsigned::<u32>(&json!("1.5e3")), Ok(1500));
        assert_eq!(unsigned::<u32>(&json!("1.0e2")), Ok(100));
        assert_eq!(unsigned::<u32>(&json!("2.0")), Ok(2));
        assert_eq!(unsigned::<u32>(&json!("0")), Ok(0));
        assert_eq!(unsigned::<u32>(&json!("0.0")), Ok(0));
        assert_eq!(unsigned::<u32>(&json!("+5")), Ok(5));
        // a nonzero discarded fraction is not an integer
        assert_eq!(unsigned::<u32>(&json!("1.25")), Err(Error::InvalidNumber));
        // a negative nonzero value overflows an unsigned one
        assert_eq!(unsigned::<u32>(&json!("-5")), Err(Error::Overflow));
        assert_eq!(unsigned::<u32>(&json!("")), Err(Error::InvalidCharacter));
        assert_eq!(unsigned::<u32>(&json!("abc")), Err(Error::InvalidCharacter));
        assert_eq!(unsigned::<u32>(&json!(true)), Err(Error::BadConfig));
        // the type's maximum
        assert_eq!(unsigned::<u32>(&json!("4294967295")), Ok(u32::MAX));
        assert_eq!(unsigned::<u32>(&json!("4294967296")), Err(Error::Overflow));
        assert_eq!(unsigned::<u32>(&json!("1e30")), Err(Error::Overflow));
        assert_eq!(
            unsigned::<u64>(&json!("18446744073709551615")),
            Ok(u64::MAX)
        );
    }
}
