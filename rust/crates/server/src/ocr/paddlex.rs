//! POST /ocr in the PaddleX OCR serving contract: the JSON request, its file
//! and knobs, then the page loop.
//!
//! Port of `zig/src/server/ocr/paddlex.zig` (295 lines): the request decode,
//! pydantic-lax conversion, lenient base64, schema issues and URL refusals
//! are ported; the HTTP `post` handler waits for the OCR routes in the axum
//! router.

use super::fetch;
use super::lines;
use super::types::{Class, Fault, Source, SourceKind, StepError};
use crate::images;
use crate::json;
use crate::query;
use serde_json::{json, Value};

/// The request options PaddleX's fields map to.
pub use super::paddlex_reply::Options;

/// What decoding needs from the server: the PDF switch and the URL fetcher.
///
/// Upstream: `paddlex.zig:24  pub const Facts` (`fetch` is a boolean seam
/// here: true stands for a configured network fetcher).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    pub pdf: bool,
    pub fetch: bool,
}

impl Facts {
    /// Upstream: `paddlex.zig:29  pub fn of` (config flags passed directly).
    pub fn of(pdf: bool, vision_urls: bool) -> Facts {
        Facts {
            pdf,
            fetch: vision_urls,
        }
    }
}

/// A decoded request: the reply's options and its one file.
///
/// Upstream: `paddlex.zig:35  pub const Request`.
#[derive(Clone, Debug)]
pub struct Request {
    pub options: Options,
    pub source: Source,
}

/// One validation error as PaddleX's 422 lists it; `loc` is dot-joined.
///
/// Upstream: `paddlex.zig:52  pub const Issue`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    pub type_: String,
    pub loc: String,
    pub msg: String,
}

/// The fields as PaddleX's schema types them, each read as pydantic's lax
/// mode reads it.
///
/// Upstream: `paddlex.zig:86  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Boolean,
    Integer,
    String,
    Number,
}

/// Upstream: `paddlex.zig:87  const typed`.
const TYPED: [(&str, Kind); 12] = [
    ("logId", Kind::String),
    ("useDocOrientationClassify", Kind::Boolean),
    ("useDocUnwarping", Kind::Boolean),
    ("useTextlineOrientation", Kind::Boolean),
    ("textDetLimitSideLen", Kind::Integer),
    ("textDetLimitType", Kind::String),
    ("textDetThresh", Kind::Number),
    ("textDetBoxThresh", Kind::Number),
    ("textDetUnclipRatio", Kind::Number),
    ("textRecScoreThresh", Kind::Number),
    ("returnWordBox", Kind::Boolean),
    ("visualize", Kind::Boolean),
];

/// Knobs that change which text a detector returns: refused unless null (or
/// false, for the switches).
///
/// Upstream: `paddlex.zig:102  const switches`.
const SWITCHES: [&str; 3] = [
    "useDocOrientationClassify",
    "useDocUnwarping",
    "useTextlineOrientation",
];
/// Upstream: `paddlex.zig:103  const detector`.
const DETECTOR: [&str; 5] = [
    "textDetLimitSideLen",
    "textDetLimitType",
    "textDetThresh",
    "textDetBoxThresh",
    "textDetUnclipRatio",
];

fn schema(fault: &mut Fault, issues: &[Issue]) -> Result<Request, StepError> {
    let list: Vec<Value> = issues
        .iter()
        .map(|i| json!({"type": i.type_, "loc": i.loc, "msg": i.msg}))
        .collect();
    let message = serde_json::to_string(&Value::Array(list)).unwrap_or_else(|_| "[]".into());
    fault.fail(Class::BadInput, message)?;
    unreachable!("fault.fail returned Ok")
}

fn bad<T>(fault: &mut Fault, message: impl Into<String>) -> Result<T, StepError> {
    fault.fail(Class::BadInput, message)?;
    unreachable!("fault.fail returned Ok")
}

/// The request's fields checked as docs/api.md OCR: PaddleX states, and the
/// file's bytes; `null`: absent.
///
/// Upstream: `paddlex.zig:120  pub fn decode`.
pub fn decode(body: Value, facts: Facts, fault: &mut Fault) -> Result<Request, StepError> {
    decode_with(body, facts, None, fault)
}

/// `decode` with the server's URL fetch seam (port-added, for the HTTP route).
pub fn decode_with(
    body: Value,
    facts: Facts,
    fetch: Option<crate::images::Fetch<'_>>,
    fault: &mut Fault,
) -> Result<Request, StepError> {
    let Some(obj) = body.as_object() else {
        return schema(
            fault,
            &[Issue {
                type_: "model_attributes_type".into(),
                loc: "body".into(),
                msg: "the body must be a JSON object".into(),
            }],
        );
    };
    let mut issues: Vec<Issue> = Vec::new();
    let file = obj.get("file");
    if file.is_none() {
        issues.push(Issue {
            type_: "missing".into(),
            loc: "body.file".into(),
            msg: "Field required".into(),
        });
    }
    if let Some(f) = file {
        if !f.is_string() {
            issues.push(Issue {
                type_: "string_type".into(),
                loc: "body.file".into(),
                msg: "Input should be a valid string".into(),
            });
        }
    }
    // Literal[0, 1] in lax mode: a bool or a number equal to 0 or 1 is that
    // literal; a string is not
    let mut file_type: Option<bool> = None; // true: 1 (an image), false: 0 (a PDF)
    if let Some(v) = json::field(&body, "fileType") {
        file_type = file_type_of(v);
        if file_type.is_none() {
            issues.push(Issue {
                type_: "literal_error".into(),
                loc: "body.fileType".into(),
                msg: "fileType must be 0 (a PDF) or 1 (an image)".into(),
            });
        }
    }
    let mut fields: [Option<Value>; 12] = std::array::from_fn(|_| None);
    for (i, (name, kind)) in TYPED.iter().enumerate() {
        if let Some(v) = json::field(&body, name) {
            match lax(v.clone(), *kind) {
                Lax::Ok(c) => fields[i] = Some(c),
                Lax::Bad(t, msg) => issues.push(Issue {
                    type_: t.into(),
                    loc: format!("body.{name}"),
                    msg: msg.into(),
                }),
            }
        }
    }
    if !issues.is_empty() {
        return schema(fault, &issues);
    }
    let get = |name: &str| -> Option<&Value> {
        TYPED
            .iter()
            .position(|(n, _)| *n == name)
            .and_then(|i| fields[i].as_ref())
    };
    for name in SWITCHES {
        if let Some(v) = get(name) {
            if v.as_bool() == Some(true) {
                issues.push(Issue {
                    type_: "unsupported".into(),
                    loc: format!("body.{name}"),
                    msg: "TensorFold reads the page as sent, with no preprocessing; send null or false".into(),
                });
            }
        }
    }
    for name in DETECTOR {
        if get(name).is_some() {
            issues.push(Issue {
                type_: "unsupported".into(),
                loc: format!("body.{name}"),
                msg: "TensorFold has no text detector to apply this to; send null".into(),
            });
        }
    }
    if !issues.is_empty() {
        return schema(fault, &issues);
    }
    let o = Options {
        thresh: get("textRecScoreThresh")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        word_box: get("returnWordBox")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        visualize: get("visualize")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    };
    let raw = file.and_then(Value::as_str).unwrap_or("");
    let bytes = file_bytes(fault, raw, facts, fetch)?;
    // the image signature first: a PNG may hold "%PDF-" in an early text
    // chunk
    let is_image = matches!(
        images::sniff(&bytes),
        images::Format::Png | images::Format::Jpeg | images::Format::Webp
    );
    let head = &bytes[..bytes.len().min(1024)];
    let is_pdf = !is_image && head.windows(5).any(|w| w == b"%PDF-");
    let want_pdf: Option<bool> = file_type.map(|image| !image);
    // a file that is neither kind is refused below, whatever fileType says
    if let Some(w) = want_pdf {
        if w != is_pdf && (is_pdf || is_image) {
            let named = if w { "a PDF" } else { "an image" };
            let got = if is_pdf { "a PDF" } else { "an image" };
            let file_type_num = if w { 0 } else { 1 };
            let send = if w { 1 } else { 0 };
            return bad(
                fault,
                format!(
                    "fileType {file_type_num} names {named}, but the file is {got}; send fileType {send}, or leave fileType out"
                ),
            );
        }
    }
    if is_pdf {
        if !facts.pdf {
            return bad(fault, crate::pdf::OFF_MESSAGE);
        }
        // read to the page budget, as PaddleX's OCR docs read
        // max_num_input_imgs pages; numPages keeps the count
        return Ok(Request {
            options: o,
            source: Source {
                name: "file".into(),
                bytes,
                kind: SourceKind::Pdf,
                sel: crate::pdf::Selection::First(u32::MAX),
            },
        });
    }
    if !is_image {
        return bad(
            fault,
            "the file is neither a PDF nor a PNG, JPEG or WebP image (TIFF is not read)",
        );
    }
    Ok(Request {
        options: o,
        source: Source {
            name: "file".into(),
            bytes,
            kind: SourceKind::Image,
            sel: crate::pdf::Selection::AllWithin(1),
        },
    })
}

fn file_type_of(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                return match i {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                };
            }
            if let Some(u) = n.as_u64() {
                return match u {
                    0 => Some(false),
                    1 => Some(true),
                    _ => None,
                };
            }
            let f = n.as_f64()?;
            if f == 0.0 {
                Some(false)
            } else if f == 1.0 {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A converted value, or a pydantic error type and message.
///
/// Upstream: `paddlex.zig:180  pub const Lax`.
#[derive(Clone, Debug, PartialEq)]
pub enum Lax {
    Ok(Value),
    Bad(&'static str, &'static str),
}

const FINITE: Lax = Lax::Bad(
    "finite_number",
    "a finite number is expected; infinity, NaN and numbers past the float range are not",
);

/// `v` read as pydantic's lax mode reads `k`; a number must also be finite.
///
/// Upstream: `paddlex.zig:183  pub fn lax`.
pub fn lax(v: Value, k: Kind) -> Lax {
    match k {
        Kind::String => {
            if v.is_string() {
                Lax::Ok(v)
            } else {
                Lax::Bad("string_type", "Input should be a valid string")
            }
        }
        Kind::Boolean => {
            let no = Lax::Bad(
                "bool_parsing",
                "Input should be a valid boolean, unable to interpret input",
            );
            let wrong = Lax::Bad(
                "bool_type",
                "a boolean is expected: true, false, 0, 1, or a word such as yes or off",
            );
            match v {
                Value::Bool(_) => Lax::Ok(v),
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        if i == 0 || i == 1 {
                            return Lax::Ok(Value::Bool(i == 1));
                        }
                        if n.is_i64() || n.is_u64() {
                            return no;
                        }
                    }
                    if let Some(u) = n.as_u64() {
                        if u == 0 || u == 1 {
                            return Lax::Ok(Value::Bool(u == 1));
                        }
                        return no;
                    }
                    let Some(f) = n.as_f64() else { return wrong };
                    if f == 0.0 || f == 1.0 {
                        Lax::Ok(Value::Bool(f == 1.0))
                    } else if f.is_finite() && f == f.trunc() {
                        no
                    } else {
                        wrong
                    }
                }
                Value::String(ref s) => match query::boolean(s.as_bytes()) {
                    Some(b) => Lax::Ok(Value::Bool(b)),
                    None => no,
                },
                _ => wrong,
            }
        }
        Kind::Integer => match v {
            Value::Number(ref n) if n.is_i64() || n.is_u64() => Lax::Ok(v),
            Value::Number(ref n) => {
                let Some(f) = n.as_f64() else { return FINITE };
                if !f.is_finite() {
                    FINITE
                } else if f == f.trunc() {
                    Lax::Ok(v)
                } else {
                    Lax::Bad(
                        "int_from_float",
                        "an integer is expected; this number has a fractional part",
                    )
                }
            }
            Value::Bool(b) => Lax::Ok(Value::from(if b { 1i64 } else { 0i64 })),
            // past i64 an integer string stays text: it is never the default,
            // so the knob check refuses it
            Value::String(ref s) => {
                let trimmed = lines::trim_space(s.as_bytes());
                if int_text(trimmed) {
                    Lax::Ok(v)
                } else {
                    Lax::Bad(
                        "int_parsing",
                        "Input should be a valid integer, unable to parse string as an integer",
                    )
                }
            }
            _ => Lax::Bad("int_type", "Input should be a valid integer"),
        },
        Kind::Number => {
            let f: f64 = match v {
                Value::Number(ref n) => match n.as_f64() {
                    Some(f) => f,
                    None => return FINITE,
                },
                Value::Bool(b) => {
                    if b {
                        1.0
                    } else {
                        0.0
                    }
                }
                Value::String(ref s) => {
                    let trimmed = lines::trim_space(s.as_bytes());
                    match float_text(trimmed) {
                        Some(f) => f,
                        None => {
                            return Lax::Bad(
                                "float_parsing",
                                "Input should be a valid number, unable to parse string as a number",
                            );
                        }
                    }
                }
                _ => {
                    return Lax::Bad(
                        "float_type",
                        "a number is expected: an integer, a float or a numeric string",
                    );
                }
            };
            if f.is_finite() {
                Lax::Ok(json!(f))
            } else {
                FINITE
            }
        }
    }
}

/// An integer as pydantic reads a string: a sign, digits, then optionally
/// "." and zeros only; any length.
///
/// Upstream: `paddlex.zig:226  fn intText`.
fn int_text(s: &[u8]) -> bool {
    let mut i = if s.first().is_some_and(|&c| c == b'+' || c == b'-') {
        1
    } else {
        0
    };
    let digits = i;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return false;
    }
    if i < s.len() && s[i] == b'.' {
        i += 1;
        while i < s.len() && s[i] == b'0' {
            i += 1;
        }
    }
    i == s.len()
}

/// A float in decimal syntax only (sign, digits, ".", digits, exponent; or
/// inf, infinity, nan); None otherwise.
///
/// Upstream: `paddlex.zig:240  fn floatText`.
fn float_text(s: &[u8]) -> Option<f64> {
    let mut i = if s.first().is_some_and(|&c| c == b'+' || c == b'-') {
        1
    } else {
        0
    };
    let rest = &s[i..];
    for word in [b"inf".as_slice(), b"infinity", b"nan"] {
        if rest.eq_ignore_ascii_case(word) {
            return Some(f64::INFINITY);
        }
    }
    let mut digits = 0usize;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < s.len() && s[i] == b'.' {
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        i += 1;
        if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
            i += 1;
        }
        let exp = i;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp {
            return None;
        }
    }
    if i != s.len() {
        return None;
    }
    std::str::from_utf8(s).ok()?.parse::<f64>().ok()
}

/// The file's bytes: base64 (decoded leniently), a data URL, or an https URL
/// fetched when --vision-urls is on.
///
/// Upstream: `paddlex.zig:271  fn fileBytes`.
fn file_bytes(
    fault: &mut Fault,
    raw: &str,
    facts: Facts,
    fetch: Option<crate::images::Fetch<'_>>,
) -> Result<Vec<u8>, StepError> {
    let text = trim_ascii(raw);
    if starts_ignore_case(text, "data:") {
        return match images::data_bytes_of(
            text,
            crate::ocr::HTTP_BODY_LIMIT,
            "file",
        ) {
            Ok(b) => Ok(b),
            Err(refused) => bad(fault, refused.message),
        };
    }
    if starts_ignore_case(text, "http://") || starts_ignore_case(text, "https://") {
        let got = if facts.fetch {
            match fetch {
                Some(f) => {
                    let getter = |u: &str| (f.get)(u, crate::images::MAX_IMAGE_BYTES, 0, &[]);
                    fetch::https(Some(&getter), text, facts.pdf)
                }
                None => fetch::https(None, text, facts.pdf),
            }
        } else {
            fetch::https(None, text, facts.pdf)
        };
        return match got {
            fetch::Got::Bytes(b) => Ok(b),
            fetch::Got::Refused(m) => bad(fault, m),
        };
    }
    match base64(text) {
        Some(b) => Ok(b),
        None => bad(fault, "file is not base64 data, a data: URL or an https:// URL"),
    }
}

fn trim_ascii(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r', '\n'])
}

fn starts_ignore_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Base64 as Python's `b64decode` reads it: bytes outside the alphabet
/// skipped, the padding repaired; None if none.
///
/// Upstream: `paddlex.zig:298  pub fn base64`.
pub fn base64(text: &str) -> Option<Vec<u8>> {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut clean: Vec<u8> = Vec::with_capacity(text.len() + 3);
    for &c in text.as_bytes() {
        if c.is_ascii_alphanumeric() || c == b'+' || c == b'/' {
            clean.push(c);
        }
    }
    let mut n = clean.len();
    if n == 0 || n % 4 == 1 {
        return None;
    }
    // the last character's bits past the data are ignored, as Python
    // ignores them: 4 before "==", 2 before "="
    let tail = n % 4;
    if tail != 0 {
        let last = clean[n - 1];
        let at = ALPHABET.iter().position(|&a| a == last)?;
        clean[n - 1] = ALPHABET[at & if tail == 2 { 0b110000 } else { 0b111100 }];
    }
    while n % 4 != 0 {
        clean.push(b'=');
        n += 1;
    }
    let mut out = Vec::with_capacity(n / 4 * 3);
    for chunk in clean.chunks(4) {
        let last_chunk = chunk.as_ptr_range().end == clean.as_ptr_range().end;
        let mut vals = [0u8; 4];
        let mut pad = 0usize;
        for (i, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                if !last_chunk || i < 2 {
                    return None;
                }
                pad += 1;
                vals[i] = 0;
            } else {
                if pad > 0 {
                    return None;
                }
                vals[i] = ALPHABET.iter().position(|&a| a == c)? as u8;
            }
        }
        if pad == 1 && vals[2] & 0x3 != 0 {
            return None;
        }
        if pad == 2 && vals[1] & 0xF != 0 {
            return None;
        }
        out.push((vals[0] << 2) | (vals[1] >> 4));
        if pad < 2 {
            out.push((vals[1] << 4) | (vals[2] >> 2));
        }
        if pad < 1 {
            out.push((vals[2] << 6) | vals[3]);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::test_support;
    use serde_json::Value;

    fn value(text: &str) -> Value {
        crate::json_parse::parse_text(text.as_bytes()).unwrap()
    }

    const FACTS: Facts = Facts {
        pdf: false,
        fetch: false,
    };

    fn png_field() -> String {
        let png = test_support::png(4, 3);
        crate::image_progress::base64_encode(&png)
    }

    fn issues(fault: &Fault) -> Vec<Value> {
        value(&fault.message).as_array().unwrap().clone()
    }

    #[test]
    fn base64_skips_bytes_outside_the_alphabet_and_repairs_its_padding() {
        // upstream paddlex_test.zig:20
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
        assert_eq!(base64(" aGVs bG8 ").unwrap(), b"hello");
        assert_eq!(base64("aGVsbG8=*=").unwrap(), b"hello");
        assert_eq!(base64("aGk").unwrap(), b"hi");
        assert_eq!(base64("aGVsb"), None);
        assert_eq!(base64(""), None);
        assert_eq!(base64("!!**"), None);
        assert_eq!(base64("rkJggg==").unwrap(), [0xae, 0x42, 0x60, 0x82]);
        assert_eq!(base64("rkJggh==").unwrap(), [0xae, 0x42, 0x60, 0x82]);
        assert_eq!(base64("aGl=").unwrap(), b"hi");
    }

    #[test]
    fn fields_convert_as_pydantics_lax_mode_converts_them_and_numbers_must_be_finite() {
        // upstream paddlex_test.zig:36. The non-finite JSON number literal
        // `1e999` is omitted: serde_json's Value cannot hold infinity and the
        // server's json_parse reads it as null (the map's named number-edge
        // gap); its string spellings `"inf"`/`"NaN"` cover the finite check.
        let cases: [(&str, Kind, Option<&str>); 33] = [
            ("1.0", Kind::Integer, None),
            ("1.5", Kind::Integer, Some("int_from_float")),
            ("\"1\"", Kind::Integer, None),
            ("\"x\"", Kind::Integer, Some("int_parsing")),
            ("true", Kind::Integer, None),
            ("\"1.0\"", Kind::Integer, None),
            ("\"-3.00\"", Kind::Integer, None),
            ("\"1.5\"", Kind::Integer, Some("int_parsing")),
            ("\"9223372036854775808\"", Kind::Integer, None),
            ("\"\\u00a01\\u00a0\"", Kind::Integer, None),
            ("[]", Kind::Integer, Some("int_type")),
            ("0", Kind::Boolean, None),
            ("1.0", Kind::Boolean, None),
            ("2", Kind::Boolean, Some("bool_parsing")),
            ("2.0", Kind::Boolean, Some("bool_parsing")),
            ("1.5", Kind::Boolean, Some("bool_type")),
            ("\"OFF\"", Kind::Boolean, None),
            ("\"y\"", Kind::Boolean, None),
            ("\"maybe\"", Kind::Boolean, Some("bool_parsing")),
            ("[]", Kind::Boolean, Some("bool_type")),
            ("\"0.5\"", Kind::Number, None),
            ("\"\\u00a00.5\\u2003\"", Kind::Number, None),
            ("\".5e-1\"", Kind::Number, None),
            ("\"x\"", Kind::Number, Some("float_parsing")),
            ("\"0x1p0\"", Kind::Number, Some("float_parsing")),
            ("\"1e\"", Kind::Number, Some("float_parsing")),
            ("3", Kind::Number, None),
            ("true", Kind::Number, None),
            ("\"inf\"", Kind::Number, Some("finite_number")),
            ("\"-Infinity\"", Kind::Number, Some("finite_number")),
            ("\"NaN\"", Kind::Number, Some("finite_number")),
            ("[]", Kind::Number, Some("float_type")),
            ("1", Kind::String, Some("string_type")),
        ];
        for (text, kind, want) in cases {
            match lax(value(text), kind) {
                Lax::Ok(_) => {
                    assert_eq!(want, None, "{text} accepted, want {want:?}");
                }
                Lax::Bad(t, _) => {
                    assert_eq!(Some(t), want, "{text}");
                }
            }
        }
        assert_eq!(
            lax(value("\"0.5\""), Kind::Number),
            Lax::Ok(json!(0.5))
        );
        assert_eq!(lax(value("\"OFF\""), Kind::Boolean), Lax::Ok(json!(false)));
        assert_eq!(lax(value("1"), Kind::Boolean), Lax::Ok(json!(true)));
        assert_eq!(lax(value("true"), Kind::Number), Lax::Ok(json!(1.0)));
        assert_eq!(
            lax(value("\"\\u00a00.5\\u2003\""), Kind::Number),
            Lax::Ok(json!(0.5))
        );
        assert_eq!(lax(value("true"), Kind::Integer), Lax::Ok(json!(1)));
        // converted values drive the knob checks and the options; a
        // non-finite threshold is refused before any page
        let mut fault = Fault::default();
        let ok = format!(
            "{{\"file\": \"{}\", \"useDocUnwarping\": 0, \"useTextlineOrientation\": \"false\", \"visualize\": \"off\", \"textRecScoreThresh\": \"0.5\", \"returnWordBox\": 1}}",
            png_field()
        );
        let r = decode(value(&ok), FACTS, &mut fault).unwrap();
        assert_eq!(
            r.options,
            Options {
                thresh: 0.5,
                word_box: true,
                visualize: false
            }
        );
        let inf = format!(
            "{{\"file\": \"{}\", \"textRecScoreThresh\": \"inf\"}}",
            png_field()
        );
        assert!(matches!(decode(value(&inf), FACTS, &mut fault), Err(StepError::Faulted(_))));
        assert_eq!(issues(&fault)[0]["type"], "finite_number");
        let on = format!(
            "{{\"file\": \"{}\", \"useDocUnwarping\": \"yes\"}}",
            png_field()
        );
        assert!(matches!(decode(value(&on), FACTS, &mut fault), Err(StepError::Faulted(_))));
        assert_eq!(issues(&fault)[0]["type"], "unsupported");
    }

    #[test]
    fn polygon_corners_round_half_to_even_as_pythons_round_does() {
        // upstream paddlex_test.zig:107
        use super::super::geometry;
        assert_eq!(geometry::round_even(10.5), 10.0);
        assert_eq!(geometry::round_even(4.5), 4.0);
        assert_eq!(geometry::round_even(11.5), 12.0);
        assert_eq!(geometry::round_even(2.4999), 2.0);
        assert_eq!(geometry::round_even(2.5001), 3.0);
        let q = [[10.5, 4.5], [21.5, 4.5], [21.5, 14.5], [10.5, 14.5]];
        assert_eq!(
            geometry::paddle_poly(q, 100, 100),
            [[10, 4], [22, 4], [22, 14], [10, 14]]
        );
        let thin = [[10.4, 4.5], [10.5, 4.5], [10.5, 9.5], [10.4, 9.5]];
        assert_eq!(
            geometry::paddle_poly(thin, 100, 100),
            [[10, 4], [11, 4], [11, 10], [10, 10]]
        );
    }

    #[test]
    fn schema_errors_list_each_field_with_a_dot_joined_loc_nulls_and_false_switches_pass() {
        // upstream paddlex_test.zig:130
        let mut fault = Fault::default();
        assert!(matches!(
            decode(
                value("{\"fileType\": 2, \"visualize\": \"maybe\", \"textRecScoreThresh\": \"x\"}"),
                FACTS,
                &mut fault
            ),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::BadInput);
        let got = issues(&fault);
        let want = [
            ("missing", "body.file"),
            ("literal_error", "body.fileType"),
            ("float_parsing", "body.textRecScoreThresh"),
            ("bool_parsing", "body.visualize"),
        ];
        assert_eq!(got.len(), want.len());
        for (g, (t, loc)) in got.iter().zip(want.iter()) {
            assert_eq!(g["type"], *t);
            assert_eq!(g["loc"], *loc);
            assert!(!g["msg"].as_str().unwrap().is_empty());
        }
        assert_eq!(got[0]["msg"], "Field required");
        assert_eq!(got[1]["msg"], "fileType must be 0 (a PDF) or 1 (an image)");
        assert_eq!(
            got[2]["msg"],
            "Input should be a valid number, unable to parse string as a number"
        );
        assert_eq!(
            got[3]["msg"],
            "Input should be a valid boolean, unable to interpret input"
        );
        assert!(matches!(decode(value("[1]"), FACTS, &mut fault), Err(StepError::Faulted(_))));
        assert_eq!(issues(&fault)[0]["loc"], "body");
        assert_eq!(issues(&fault)[0]["msg"], "the body must be a JSON object");
        assert!(matches!(
            decode(value("{\"file\": null}"), FACTS, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(issues(&fault)[0]["type"], "string_type");
        // content-changing knobs name their fields; the switches pass when
        // false, every knob when null
        let knobs = format!(
            "{{\"file\": \"{}\", \"useDocUnwarping\": true, \"textDetBoxThresh\": 0.5, \"useTextlineOrientation\": false}}",
            png_field()
        );
        assert!(matches!(decode(value(&knobs), FACTS, &mut fault), Err(StepError::Faulted(_))));
        let named = issues(&fault);
        assert_eq!(named.len(), 2);
        assert_eq!(named[0]["loc"], "body.useDocUnwarping");
        assert_eq!(named[1]["loc"], "body.textDetBoxThresh");
        let nulls = format!(
            "{{\"file\": \"{}\", \"fileType\": 1, \"logId\": null, \"useDocOrientationClassify\": false, \"useDocUnwarping\": false, \"useTextlineOrientation\": null, \"textDetLimitSideLen\": null, \"textDetLimitType\": null, \"textDetThresh\": null, \"textDetBoxThresh\": null, \"textDetUnclipRatio\": null, \"textRecScoreThresh\": 1, \"returnWordBox\": true, \"visualize\": false, \"unknown\": 3}}",
            png_field()
        );
        let r = decode(value(&nulls), FACTS, &mut fault).unwrap();
        assert_eq!(
            r.options,
            Options {
                thresh: 1.0,
                word_box: true,
                visualize: false
            }
        );
        assert_eq!(r.source.kind, SourceKind::Image);
        let bare = format!("{{\"file\": \"{}\"}}", png_field());
        let r = decode(value(&bare), FACTS, &mut fault).unwrap();
        assert_eq!(r.options, Options::default());
    }

    #[test]
    fn the_files_kind_urls_and_pdfs_are_checked_with_paddlexs_words_where_they_fit() {
        // upstream paddlex_test.zig:183
        let png = png_field();
        let mut fault = Fault::default();
        let cases: [(&str, &str, &str); 9] = [
            ("!!!", "", "file is not base64 data, a data: URL or an https:// URL"),
            ("R0lGODlhAQABAAAAACw=", "", "the file is neither a PDF nor a PNG, JPEG or WebP image (TIFF is not read)"),
            ("R0lGODlhAQABAAAAACw=", ", \"fileType\": 0", "the file is neither a PDF nor a PNG, JPEG or WebP image (TIFF is not read)"),
            (&png, ", \"fileType\": 0", "fileType 0 names a PDF, but the file is an image; send fileType 1, or leave fileType out"),
            ("JVBERi0xLjQK", ", \"fileType\": 1", "fileType 1 names an image, but the file is a PDF; send fileType 0, or leave fileType out"),
            ("JVBERi0xLjQK", "", "--vision-pdf"),
            ("http://example.com/a.png", "", "public HTTPS URLs"),
            ("https://example.com/a.png", "", "--vision-urls"),
            ("data:image/png;base64,!!", "", "invalid file data URL encoding"),
        ];
        for (file, extra, says) in cases {
            let body = format!("{{\"file\": \"{file}\"{extra}}}");
            assert!(matches!(decode(value(&body), FACTS, &mut fault), Err(StepError::Faulted(_))));
            assert_eq!(fault.class, Class::BadInput);
            assert!(fault.message.contains(says), "{file}: {}", fault.message);
        }
        // a PNG with "%PDF-1.7" in an early text chunk is an image: the
        // signature is read first
        let real = test_support::png(4, 3);
        let mut tagged = Vec::new();
        tagged.extend_from_slice(&real[..33]); // the signature and IHDR
        test_support::chunk(&mut tagged, b"tEXt", b"Comment\0%PDF-1.7");
        tagged.extend_from_slice(&real[33..]);
        let field = crate::image_progress::base64_encode(&tagged);
        let pdf_facts = Facts {
            pdf: true,
            fetch: false,
        };
        for extra in ["", ", \"fileType\": 1"] {
            let body = format!("{{\"file\": \"{field}\"{extra}}}");
            let got = decode(value(&body), pdf_facts, &mut fault).unwrap();
            assert_eq!(got.source.kind, SourceKind::Image);
        }
        let body = format!("{{\"file\": \"{field}\", \"fileType\": 0}}");
        assert!(matches!(decode(value(&body), pdf_facts, &mut fault), Err(StepError::Faulted(_))));
        assert!(fault.message.contains("fileType 0 names a PDF"));
        // fileType is Literal[0, 1] in lax mode: a bool or a number equal to
        // 0 or 1 counts; a string does not
        for ft in ["1", "1.0", "true"] {
            let body = format!("{{\"file\": \"{png}\", \"fileType\": {ft}}}");
            let got = decode(value(&body), FACTS, &mut fault).unwrap();
            assert_eq!(got.source.kind, SourceKind::Image);
        }
        for ft in ["0", "0.0", "false"] {
            let body = format!("{{\"file\": \"{png}\", \"fileType\": {ft}}}");
            assert!(matches!(decode(value(&body), FACTS, &mut fault), Err(StepError::Faulted(_))));
            assert!(fault.message.contains("fileType 0 names a PDF"));
        }
        for ft in ["\"1\"", "2.0", "0.5"] {
            let body = format!("{{\"file\": \"{png}\", \"fileType\": {ft}}}");
            assert!(matches!(decode(value(&body), FACTS, &mut fault), Err(StepError::Faulted(_))));
            assert_eq!(issues(&fault)[0]["type"], "literal_error");
        }
        // a PDF is read to the page budget, never refused for its length
        let r = decode(
            value("{\"file\": \"JVBERi0xLjQK\", \"fileType\": 0}"),
            pdf_facts,
            &mut fault,
        )
        .unwrap();
        assert_eq!(r.source.kind, SourceKind::Pdf);
        assert_eq!(r.source.sel, crate::pdf::Selection::First(u32::MAX));
    }
}
