//! Typed config.json field reads (no defaults or pins): each refusal names
//! its source and field.
//!
//! Port of `zig/src/core/config_fields.zig` (118 lines) and its three
//! walks in `config_fields_test.zig`.
//!
//! The document is parsed with `serde_json`, except that number tokens which
//! `std.json` would keep as `number_string` (an integer past `i64`, or a
//! float that overflows `f64`) are tagged before parsing so the refusals can
//! still name "a number past 64 bits" exactly.

use serde_json::{Map, Value};

/// One object's fields, as `std.json.ObjectMap` in upstream.
pub type Object = Map<String, Value>;

/// The field layer's refusal (upstream's `error{BadConfigField}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfigField,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadConfigField")
    }
}

impl std::error::Error for Error {}

/// Prefix of a tagged number token: `std.json`'s `number_string` variant.
const NUMBER_STRING_PREFIX: &str = "\0tf.ns:";

/// Why the last read refused, e.g.
/// `"config.json text_config: hidden_size is missing"`, in the caller's
/// storage (upstream's `Problem`).
#[derive(Clone)]
pub struct Problem {
    pub bytes: [u8; 256],
    pub len: usize,
}

impl Default for Problem {
    fn default() -> Self {
        Problem {
            bytes: [0u8; 256],
            len: 0,
        }
    }
}

impl Problem {
    /// The refusal text (upstream's `text`).
    pub fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }

    /// Format a refusal into the fixed buffer, cutting at its end rather
    /// than growing (upstream's `refuse`).
    pub fn refuse(&mut self, source: &str, key: &str, why: &str) -> Error {
        let text = format!("{source}: {key} {why}");
        let mut n = text.len().min(self.bytes.len());
        // Keep the stored prefix valid UTF-8 when the cut lands mid-scalar.
        while n > 0 && !text.is_char_boundary(n) {
            n -= 1;
        }
        self.bytes[..n].copy_from_slice(&text.as_bytes()[..n]);
        self.len = n;
        Error::BadConfigField
    }
}

/// Where a value came from: the document part (`config.json text_config`)
/// and the key (upstream's `At`).
#[derive(Clone, Copy, Debug)]
pub struct At<'a> {
    pub source: &'a str,
    pub key: &'a str,
}

/// An integer's inclusive bounds, checked before any narrowing
/// (upstream's `Ints`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ints {
    pub min: i64,
    pub max: i64,
}

impl Default for Ints {
    fn default() -> Self {
        Ints {
            min: 0,
            max: i64::MAX,
        }
    }
}

/// What a present `null` means for an optional key: refused, or the same as
/// an absent key (upstream's `Nulls`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Nulls {
    #[default]
    Refused,
    Absent,
}

/// The JSON kind a refusal names (upstream's `kind`).
fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a bool",
        Value::Number(n) => {
            if n.is_i64() {
                "an integer"
            } else if n.is_u64() {
                "a number past 64 bits"
            } else {
                "a float"
            }
        }
        Value::String(s) if s.starts_with(NUMBER_STRING_PREFIX) => "a number past 64 bits",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// The integer types `int` admits, with `std.math.cast`'s refusal name
/// (`@typeName(T)` upstream).
pub trait ConfigInt: Sized {
    const NAME: &'static str;
    fn from_i64(n: i64) -> Option<Self>;
}

macro_rules! config_int {
    ($($t:ty => $name:literal),* $(,)?) => {
        $(
            impl ConfigInt for $t {
                const NAME: &'static str = $name;
                fn from_i64(n: i64) -> Option<Self> {
                    <$t>::try_from(n).ok()
                }
            }
        )*
    };
}

config_int!(
    i64 => "i64",
    i32 => "i32",
    i16 => "i16",
    i8 => "i8",
    isize => "isize",
    u64 => "u64",
    u32 => "u32",
    u16 => "u16",
    u8 => "u8",
    usize => "usize",
);

/// Whether a raw JSON number token is one `std.json` keeps as a
/// `number_string`: an integer token past `i64`, or a float token past
/// `f64`'s finite range.
fn number_string_token(token: &str) -> bool {
    if !token.contains(['.', 'e', 'E']) {
        return token.parse::<i64>().is_err();
    }
    match token.parse::<f64>() {
        Ok(v) => !v.is_finite(),
        Err(_) => true,
    }
}

/// Replace raw JSON number tokens that would be `number_string` with a
/// tagged JSON string; every other byte (including strings and escapes) is
/// copied verbatim for `serde_json` to parse.
fn encode_number_strings(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let mut in_string = false;
    while i < b.len() {
        let c = b[i];
        if in_string {
            out.push(c);
            if c == b'\\' {
                if i + 1 < b.len() {
                    out.push(b[i + 1]);
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                if c == b'"' {
                    in_string = false;
                }
                i += 1;
            }
            continue;
        }
        if c == b'"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == b'-' || c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < b.len()
                && matches!(b[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            {
                i += 1;
            }
            let token = &text[start..i];
            if number_string_token(token) {
                out.extend_from_slice(b"\"\\u0000tf.ns:");
                out.extend_from_slice(token.as_bytes());
                out.push(b'"');
            } else {
                out.extend_from_slice(token.as_bytes());
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    String::from_utf8(out).expect("input was UTF-8 and only ASCII tags were inserted")
}

/// Parse a JSON document into one object, keeping `std.json`'s number
/// classes (the `doc` helper of upstream's tests).
///
/// # Errors
/// `serde_json`'s error when the text is not a JSON object.
pub fn parse_object(text: &str) -> Result<Object, serde_json::Error> {
    serde_json::from_str(&encode_number_strings(text))
}

/// An integer-tagged value inside `range`, then cast to `T`; a float, string
/// or bool is refused, never truncated (upstream `config_fields.zig:44 int`).
///
/// # Errors
/// [`Error::BadConfigField`] with the named field and reason in `p`.
pub fn int<T: ConfigInt>(
    v: &Value,
    range: Ints,
    at: At<'_>,
    p: &mut Problem,
) -> Result<T, Error> {
    let n = match v {
        Value::Number(n) => n.as_i64(),
        _ => None,
    };
    let Some(n) = n else {
        return Err(p.refuse(
            at.source,
            at.key,
            &format!("is {}, not an integer", kind(v)),
        ));
    };
    if n < range.min || n > range.max {
        return Err(p.refuse(
            at.source,
            at.key,
            &format!("is {n}, outside {}..{}", range.min, range.max),
        ));
    }
    T::from_i64(n).ok_or_else(|| {
        p.refuse(at.source, at.key, &format!("is {n}, past {}", T::NAME))
    })
}

/// An integer or float as f64 (a number-string is refused here, so the
/// result is finite) (upstream `config_fields.zig:53 float`).
///
/// # Errors
/// [`Error::BadConfigField`] with the named field and reason in `p`.
pub fn float(v: &Value, at: At<'_>, p: &mut Problem) -> Result<f64, Error> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                return Ok(i as f64);
            }
            if n.is_f64() {
                if let Some(f) = n.as_f64() {
                    return Ok(f);
                }
            }
            Err(p.refuse(
                at.source,
                at.key,
                &format!("is {}, not a number", kind(v)),
            ))
        }
        _ => Err(p.refuse(
            at.source,
            at.key,
            &format!("is {}, not a number", kind(v)),
        )),
    }
}

/// A JSON bool; 0 and 1 are not bools here (upstream `config_fields.zig:61
/// flag`).
///
/// # Errors
/// [`Error::BadConfigField`] with the named field and reason in `p`.
pub fn flag(v: &Value, at: At<'_>, p: &mut Problem) -> Result<bool, Error> {
    match v {
        Value::Bool(b) => Ok(*b),
        _ => Err(p.refuse(
            at.source,
            at.key,
            &format!("is {}, not a bool", kind(v)),
        )),
    }
}

/// One object's fields, read under one source name into one Problem
/// (upstream `config_fields.zig:68 Reader`).
pub struct Reader<'a> {
    pub object: &'a Object,
    pub source: &'a str,
    pub problem: &'a mut Problem,
}

impl<'a> Reader<'a> {
    pub fn at<'k>(&self, key: &'k str) -> At<'k>
    where
        'a: 'k,
    {
        At {
            source: self.source,
            key,
        }
    }

    /// The key's value; absent is refused by name (upstream
    /// `config_fields.zig:75 value`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] when the key is missing.
    pub fn value(&mut self, key: &str) -> Result<Value, Error> {
        let object = self.object;
        match object.get(key) {
            Some(v) => Ok(v.clone()),
            None => Err(self.problem.refuse(self.source, key, "is missing")),
        }
    }

    /// The key's value, null when absent (and when `null` with `Absent`); a
    /// `null` with `Refused` is refused (upstream `config_fields.zig:80
    /// optional`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] for a present `null` under `Nulls::Refused`.
    pub fn optional(&mut self, key: &str, nulls: Nulls) -> Result<Option<Value>, Error> {
        let object = self.object;
        let Some(v) = object.get(key) else {
            return Ok(None);
        };
        if !v.is_null() {
            return Ok(Some(v.clone()));
        }
        match nulls {
            Nulls::Absent => Ok(None),
            Nulls::Refused => Err(self.problem.refuse(self.source, key, "is null")),
        }
    }

    /// A required integer with inclusive bounds and type-range narrowing
    /// (upstream `config_fields.zig:88 requiredInt`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] when missing, not an integer, or outside
    /// `range`/`T`.
    pub fn required_int<T: ConfigInt>(
        &mut self,
        key: &str,
        range: Ints,
    ) -> Result<T, Error> {
        let source = self.source;
        let v = self.value(key)?;
        int::<T>(&v, range, At { source, key }, self.problem)
    }

    /// A required number as f64 (upstream `config_fields.zig:92
    /// requiredFloat`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] when missing or not a number.
    pub fn required_float(&mut self, key: &str) -> Result<f64, Error> {
        let source = self.source;
        let v = self.value(key)?;
        float(&v, At { source, key }, self.problem)
    }

    /// An optional integer with the `Nulls` rule (upstream
    /// `config_fields.zig:96 optionalInt`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] for a present `null` under `Refused` or a
    /// malformed value.
    pub fn optional_int<T: ConfigInt>(
        &mut self,
        key: &str,
        nulls: Nulls,
        range: Ints,
    ) -> Result<Option<T>, Error> {
        let source = self.source;
        let Some(v) = self.optional(key, nulls)? else {
            return Ok(None);
        };
        Ok(Some(int::<T>(&v, range, At { source, key }, self.problem)?))
    }

    /// An optional number with the `Nulls` rule (upstream
    /// `config_fields.zig:101 optionalFloat`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] for a present `null` under `Refused` or a
    /// malformed value.
    pub fn optional_float(
        &mut self,
        key: &str,
        nulls: Nulls,
    ) -> Result<Option<f64>, Error> {
        let source = self.source;
        let Some(v) = self.optional(key, nulls)? else {
            return Ok(None);
        };
        Ok(Some(float(&v, At { source, key }, self.problem)?))
    }

    /// An optional bool with the `Nulls` rule (upstream
    /// `config_fields.zig:106 optionalFlag`).
    ///
    /// # Errors
    /// [`Error::BadConfigField`] for a present `null` under `Refused` or a
    /// malformed value.
    pub fn optional_flag(
        &mut self,
        key: &str,
        nulls: Nulls,
    ) -> Result<Option<bool>, Error> {
        let source = self.source;
        let Some(v) = self.optional(key, nulls)? else {
            return Ok(None);
        };
        Ok(Some(flag(&v, At { source, key }, self.problem)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(text: &str) -> Object {
        parse_object(text).expect("fixture document")
    }

    const FIXTURE: &str = r#"{"hidden_size":5120,"eps":1e-06,"theta":10000000,"wide":1e999,"flag":true,"none":null,
 "zero":0,"neg":-1,"big":4294967296,"huge":99999999999999999999,"text":"5","real":128.9,"list":[1]}
"#;

    #[test]
    fn field_layer_a_fixtures_admitted_values_read_once_each() {
        // upstream config_fields_test.zig:15
        let object = doc(FIXTURE);
        let mut p = Problem::default();
        let mut r = Reader {
            object: &object,
            source: "config.json",
            problem: &mut p,
        };
        assert_eq!(
            r.required_int::<usize>("hidden_size", Ints { min: 1, ..Ints::default() }),
            Ok(5120)
        );
        assert_eq!(r.required_int::<u32>("zero", Ints::default()), Ok(0));
        assert_eq!(r.required_float("eps"), Ok(1e-6));
        assert_eq!(r.required_float("theta"), Ok(10000000.0)); // an integer reads as a number
        assert_eq!(
            r.optional_int::<usize>("absent", Nulls::Refused, Ints::default()),
            Ok(None)
        );
        assert_eq!(
            r.optional_int::<usize>("none", Nulls::Absent, Ints::default()),
            Ok(None)
        );
        assert_eq!(r.optional_float("none", Nulls::Absent), Ok(None));
        assert_eq!(r.optional_flag("flag", Nulls::Refused), Ok(Some(true)));
        assert_eq!(r.optional_flag("absent", Nulls::Refused), Ok(None));
        assert_eq!(r.problem.len, 0); // nothing refused, nothing written
    }

    /// One read's refusal: BadConfigField, and the Problem's exact text
    /// (upstream config_fields_test.zig:38).
    fn refused<T: PartialEq + std::fmt::Debug>(
        want: &str,
        got: Result<T, Error>,
        p: &mut Problem,
    ) {
        assert_eq!(got, Err(Error::BadConfigField));
        assert_eq!(p.text(), want);
        p.len = 0;
    }

    #[test]
    fn field_layer_each_malformed_value_is_refused_by_source_field_and_reason_nothing_is_truncated_or_coerced() {
        // upstream config_fields_test.zig:43
        let object = doc(FIXTURE);
        let mut p = Problem::default();
        let mut r = Reader {
            object: &object,
            source: "config.json text_config",
            problem: &mut p,
        };
        let u32_range = Ints {
            min: 1,
            max: i64::from(u32::MAX),
        };
        let got = r.required_int::<usize>("absent", Ints::default());
        refused(
            "config.json text_config: absent is missing",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("none", Ints::default());
        refused(
            "config.json text_config: none is null, not an integer",
            got,
            r.problem,
        );
        let got = r.optional_int::<usize>("none", Nulls::Refused, Ints::default());
        refused(
            "config.json text_config: none is null",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("text", Ints::default());
        refused(
            "config.json text_config: text is a string, not an integer",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("real", Ints::default());
        refused(
            "config.json text_config: real is a float, not an integer",
            got,
            r.problem,
        );
        let got = r.optional_int::<usize>("eps", Nulls::Absent, Ints::default());
        refused(
            "config.json text_config: eps is a float, not an integer",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("flag", Ints::default());
        refused(
            "config.json text_config: flag is a bool, not an integer",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("list", Ints::default());
        refused(
            "config.json text_config: list is an array, not an integer",
            got,
            r.problem,
        );
        let got = r.required_int::<u64>("huge", Ints::default());
        refused(
            "config.json text_config: huge is a number past 64 bits, not an integer",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("zero", u32_range);
        refused(
            "config.json text_config: zero is 0, outside 1..4294967295",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("neg", Ints::default());
        refused(
            "config.json text_config: neg is -1, outside 0..9223372036854775807",
            got,
            r.problem,
        );
        let got = r.required_int::<usize>("big", u32_range);
        refused(
            "config.json text_config: big is 4294967296, outside 1..4294967295",
            got,
            r.problem,
        );
        let got = r.required_int::<u32>("big", Ints::default());
        refused(
            "config.json text_config: big is 4294967296, past u32",
            got,
            r.problem,
        );
        let got = r.required_float("text");
        refused(
            "config.json text_config: text is a string, not a number",
            got,
            r.problem,
        );
        let got = r.required_float("none");
        refused(
            "config.json text_config: none is null, not a number",
            got,
            r.problem,
        );
        let got = r.optional_float("none", Nulls::Refused);
        refused(
            "config.json text_config: none is null",
            got,
            r.problem,
        );
        let got = r.required_float("wide");
        refused(
            "config.json text_config: wide is a number past 64 bits, not a number",
            got,
            r.problem,
        );
        let got = r.optional_flag("zero", Nulls::Refused);
        refused(
            "config.json text_config: zero is an integer, not a bool",
            got,
            r.problem,
        );
        let got = r.optional_flag("none", Nulls::Refused);
        refused(
            "config.json text_config: none is null",
            got,
            r.problem,
        );
    }

    #[test]
    fn field_layer_a_long_source_and_key_are_cut_at_the_problems_end_never_past_it() {
        // upstream config_fields_test.zig:66
        let mut p = Problem::default();
        let long = "k".repeat(300);
        let got = int::<usize>(
            &Value::String("x".to_owned()),
            Ints::default(),
            At {
                source: &long,
                key: &long,
            },
            &mut p,
        );
        assert_eq!(got, Err(Error::BadConfigField));
        assert_eq!(p.len, p.bytes.len());
        assert_eq!(p.text(), &long[..256]);
    }
}
