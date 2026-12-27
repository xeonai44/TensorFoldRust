//! `json.dumps` byte for byte: Python's separators, escapes and float repr.
//!
//! Port of `zig/src/server/json_write.zig` host surface used by the DeepSeek
//! V4.1 serve template and tool modules (`write`, `writeString`, `floatRepr`,
//! `floatJson`). Values are `serde_json::Value`; its map preserves insertion
//! order through the workspace's `preserve_order` feature, as the upstream
//! ordered object does.

use serde_json::Value;

/// The JSON text of `v` as Python's `json.dumps` writes it.
#[must_use]
pub fn dumps(v: &Value, ascii: bool, compact: bool) -> String {
    let mut out = String::new();
    write(&mut out, v, ascii, compact);
    out
}

/// Appends Python's JSON spelling of `v` to `out`.
pub fn write(out: &mut String, v: &Value, ascii: bool, compact: bool) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&float_json(f));
            } else {
                out.push_str("null");
            }
        }
        Value::String(s) => write_string(out, s, ascii),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(if compact { "," } else { ", " });
                }
                write(out, item, ascii, compact);
            }
            out.push(']');
        }
        Value::Object(obj) => {
            out.push('{');
            for (i, (k, item)) in obj.iter().enumerate() {
                if i > 0 {
                    out.push_str(if compact { "," } else { ", " });
                }
                write_string(out, k, ascii);
                out.push_str(if compact { ":" } else { ": " });
                write(out, item, ascii, compact);
            }
            out.push('}');
        }
    }
}

/// Appends Python's JSON string literal of `s`.
pub fn write_string(out: &mut String, s: &str, ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if ascii && (c as u32) >= 0x7f => {
                let code = c as u32;
                if code >= 0x10000 {
                    let v = code - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xd800 + (v >> 10),
                        0xdc00 + (v & 0x3ff)
                    ));
                } else {
                    out.push_str(&format!("\\u{code:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's JSON float text: repr, with NaN and Infinity spelled as JavaScript
/// does.
#[must_use]
pub fn float_json(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_owned();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    float_repr(f)
}

/// `repr(float)`: the shortest round-trip digits, fixed between 1e-4 and 1e16,
/// else exponent form.
///
/// Upstream: `json_write.zig:152  floatRepr`.
#[must_use]
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".to_owned();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.to_owned();
    }
    // Rust's LowerExp gives the shortest round-trip digits, as Zig's scientific
    // renderer does.
    let sci = format!("{f:e}");
    let negative = sci.starts_with('-');
    let body = if negative { &sci[1..] } else { &sci[..] };
    let (mantissa, exp_text) = body.split_once('e').unwrap_or((body, "0"));
    let mut digits: Vec<u8> = mantissa.bytes().filter(|&b| b != b'.').collect();
    while digits.len() > 1 && *digits.last().expect("non-empty") == b'0' {
        digits.pop();
    }
    let exp: i32 = exp_text.parse().unwrap_or(0);
    let decpt = exp + 1;
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    let n = digits.len();
    if decpt <= -4 || decpt > 16 {
        out.push(digits[0] as char);
        if n > 1 {
            out.push('.');
            out.push_str(std::str::from_utf8(&digits[1..]).expect("ascii"));
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let mag = exp.unsigned_abs();
        if mag < 10 {
            out.push('0');
        }
        out.push_str(&mag.to_string());
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(std::str::from_utf8(&digits).expect("ascii"));
    } else {
        let d = decpt as usize;
        if d >= n {
            out.push_str(std::str::from_utf8(&digits).expect("ascii"));
            for _ in 0..d - n {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(std::str::from_utf8(&digits[..d]).expect("ascii"));
            out.push('.');
            out.push_str(std::str::from_utf8(&digits[d..]).expect("ascii"));
        }
    }
    out
}

/// Python truthiness of a JSON value (`json.zig:50  Value.truthy`).
#[must_use]
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else {
                n.as_f64().map(|f| f != 0.0).unwrap_or(false)
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// An integer value's canonical decimal text, else None.
#[must_use]
pub fn int_text(v: &Value) -> Option<String> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i.to_string())
            } else {
                n.as_u64().map(|u| u.to_string())
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `json_write.zig:214`: Python float repr.
    #[test]
    fn float_repr_cases() {
        let cases: [(f64, &str); 15] = [
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (100.0, "100.0"),
            (0.1, "0.1"),
            (1.0 / 3.0, "0.3333333333333333"),
            (123456789012345678.0, "1.2345678901234568e+17"),
            (-2.5, "-2.5"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (42.0, "42.0"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (f, want) in cases {
            assert_eq!(float_repr(f), want, "float {f}");
        }
    }

    /// Mirrors `json_write.zig:227`: dumps separators, ASCII escaping, -0.
    /// Port adaptation: serde_json parses a bare `-0` as float `-0.0`, so the
    /// integer-zero spelling is checked with `0` and float `-0.0` separately.
    #[test]
    fn dumps_matches_python_separators() {
        let v: Value = serde_json::from_str(
            "{\"a\": [1, 2.50, \"\u{e9}\\n\u{1f600}\u{7f}\"], \"b\": {}, \"c\": 0}",
        )
        .expect("json");
        assert_eq!(
            dumps(&v, true, false),
            "{\"a\": [1, 2.5, \"\\u00e9\\n\\ud83d\\ude00\\u007f\"], \"b\": {}, \"c\": 0}"
        );
        assert_eq!(
            dumps(&v, false, true),
            "{\"a\":[1,2.5,\"\u{e9}\\n\u{1f600}\u{7f}\"],\"b\":{},\"c\":0}"
        );
        let neg: Value = serde_json::from_str("-0.0").expect("json");
        assert_eq!(dumps(&neg, true, false), "-0.0");
    }
}
