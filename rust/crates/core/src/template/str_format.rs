//! str.format() for templates: "{}" and "{N}" fields and the "{{" "}}"
//! escapes; every other field is refused.
//!
//! Port of `zig/src/core/template/str_format.zig` (50 lines). The output
//! buffer becomes owned text (ADR-047) instead of an arena-backed string.

use super::provenance::{Buffer, Str};
use super::value::{self as v, Error, Rt, Value};
use std::borrow::Cow;

/// Which field numbering the string has used so far.
///
/// Upstream: `str_format.zig:8  const Numbering`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Numbering {
    Unset,
    Auto,
    Manual,
}

/// Python's str.format on `s` with positional `args`; a keyword, attribute,
/// conversion or spec field fails by name.
///
/// Upstream: `str_format.zig:11  pub fn format`.
pub fn format<'a>(
    rt: &mut Rt,
    s: Str<'a>,
    args: &[Value<'a>],
    keywords: usize,
) -> Result<Value<'a>, Error> {
    if keywords > 0 {
        return Err(rt.fail("str.format() keyword fields are not supported".to_string()));
    }
    let t = &s.s;
    let mut out = Buffer::default();
    let mut numbering = Numbering::Unset;
    let mut next: usize = 0;
    let mut from: usize = 0;
    let mut i: usize = 0;
    while i < t.len() {
        if t[i] != b'{' && t[i] != b'}' {
            i += 1;
            continue;
        }
        out.append(&s.slice(from, i));
        if i + 1 < t.len() && t[i + 1] == t[i] {
            out.append(&s.slice(i, i + 1));
            i += 2;
            from = i;
            continue;
        }
        if t[i] == b'}' {
            return Err(rt.fail("Single '}}' encountered in format string".to_string()));
        }
        let Some(offset) = t[i + 1..].iter().position(|&c| c == b'}') else {
            return Err(rt.fail("Single '{{' encountered in format string".to_string()));
        };
        let close = i + 1 + offset;
        let field = &t[i + 1..close];
        let mut at = next;
        if field.is_empty() {
            if numbering == Numbering::Manual {
                return Err(rt.fail(
                    "cannot switch from manual field specification to automatic field numbering"
                        .to_string(),
                ));
            }
            numbering = Numbering::Auto;
            next += 1;
        } else {
            // Python's index is decimal digits alone: '+0', '-0' and '0_0'
            // are keyword names (parseInt takes them).
            for &ch in field {
                if !ch.is_ascii_digit() {
                    return Err(rt.fail(format!(
                        "str.format() field '{}' is not supported",
                        String::from_utf8_lossy(field)
                    )));
                }
            }
            at = match std::str::from_utf8(field)
                .expect("decimal digits are UTF-8")
                .parse::<usize>()
            {
                Ok(n) => n,
                Err(_) => {
                    return Err(rt.fail("Too many decimal digits in format string".to_string()));
                }
            };
            if numbering == Numbering::Auto {
                return Err(rt.fail(
                    "cannot switch from automatic field numbering to manual field specification"
                        .to_string(),
                ));
            }
            numbering = Numbering::Manual;
        }
        if at >= args.len() {
            return Err(rt.fail(format!(
                "Replacement index {at} out of range for positional args tuple"
            )));
        }
        out.append(&v::as_str(rt, &args[at])?);
        i = close + 1;
        from = i;
    }
    out.append(&s.slice(from, t.len()));
    // The buffer's text is owned here, so the value can outlive it.
    Ok(Value::Str(Str {
        s: Cow::Owned(out.text),
        safe: false,
        spans: out.spans,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::value::Seq;

    fn rendered(rt: &mut Rt, template: &'static [u8], args: &[Value<'static>]) -> String {
        let value = format(rt, Str::request(template), args, 0).expect("a format");
        match value {
            Value::Str(s) => String::from_utf8(s.s.into_owned()).expect("UTF-8"),
            _ => panic!("a string value"),
        }
    }

    /// Upstream has no walk; this one pins the fields, escapes and the
    /// Python renderings of non-string arguments.
    #[test]
    fn fields_and_escapes_render() {
        let mut rt = Rt::default();
        assert_eq!(
            rendered(&mut rt, b"{} {}", &[Value::literal(b"a"), Value::Int(2)]),
            "a 2"
        );
        assert_eq!(
            rendered(
                &mut rt,
                b"{1}-{0}",
                &[Value::literal(b"a"), Value::literal(b"b")]
            ),
            "b-a"
        );
        assert_eq!(rendered(&mut rt, b"{{}}", &[]), "{}");
        assert_eq!(rendered(&mut rt, b"a{{b}}c", &[]), "a{b}c");
        assert_eq!(
            rendered(&mut rt, b"{}", &[Value::literal("héllo".as_bytes())]),
            "héllo"
        );
        let list = rt
            .list(vec![Value::Int(1), Value::Int(2)], Seq::List)
            .unwrap();
        assert_eq!(rendered(&mut rt, b"<{}>", &[list]), "<[1, 2]>");
    }

    /// Upstream has no walk; this one pins every refusal's exact message.
    #[test]
    fn refusals_name_the_field() {
        let mut rt = Rt::default();
        let args = [Value::literal(b"a")];
        let cases: &[(&[u8], &str)] = &[
            (b"{name}", "str.format() field 'name' is not supported"),
            (b"{0.attr}", "str.format() field '0.attr' is not supported"),
            (b"{0!r}", "str.format() field '0!r' is not supported"),
            (b"{0:>4}", "str.format() field '0:>4' is not supported"),
            (
                b"{2}",
                "Replacement index 2 out of range for positional args tuple",
            ),
            (
                b"{} {0}",
                "cannot switch from automatic field numbering to manual field specification",
            ),
            (
                b"{0} {}",
                "cannot switch from manual field specification to automatic field numbering",
            ),
            (b"}", "Single '}}' encountered in format string"),
            (b"{", "Single '{{' encountered in format string"),
        ];
        for &(template, message) in cases {
            rt.msg.clear();
            let err = format(&mut rt, Str::request(template), &args, 0).unwrap_err();
            assert_eq!(err, Error::TemplateError);
            assert_eq!(rt.msg, message, "{}", String::from_utf8_lossy(template));
        }
        rt.msg.clear();
        let err = format(&mut rt, Str::request(b"{}"), &args, 1).unwrap_err();
        assert_eq!(err, Error::TemplateError);
        assert_eq!(rt.msg, "str.format() keyword fields are not supported");
    }

    /// Upstream has no walk; this one pins that an argument's request spans
    /// survive the format.
    #[test]
    fn request_spans_survive() {
        let mut rt = Rt::default();
        let args = [Value::Str(Str::request(b"hello"))];
        match format(&mut rt, Str::request(b"{}"), &args, 0).unwrap() {
            Value::Str(s) => assert_eq!(s.spans, [[0, 5]]),
            _ => panic!("a string value"),
        }
    }
}
