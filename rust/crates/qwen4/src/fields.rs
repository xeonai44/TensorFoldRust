//! Named config refusals, with no process-global diagnostic or borrowed
//! parse storage.
//!
//! Port of `zig/src/families/qwen4/fields.zig` (65 lines, std only). The
//! problem names the offending field for the reply's error, and every reader
//! refuses by name rather than defaulting.

use serde_json::{Map, Value};

/// The config object the readers walk.
pub type Object = Map<String, Value>;

/// The one admission refusal (upstream's `error.UnsupportedQwen4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedQwen4;

impl std::fmt::Display for UnsupportedQwen4 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedQwen4")
    }
}

impl std::error::Error for UnsupportedQwen4 {}

/// The refusal's field name, kept for the reply (upstream fields.zig:5
/// Problem: a fixed buffer and its length; the port's String is the same
/// truncated-at-256 name).
#[derive(Debug, Default)]
pub struct Problem {
    name: String,
    fit_hint: String,
}

impl Problem {
    pub fn new() -> Problem {
        Problem::default()
    }

    /// The offending field's name (upstream `name`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The memory hint the refusal may carry (upstream's `fit_hint`).
    pub fn fit_hint(&self) -> &str {
        &self.fit_hint
    }

    /// Set the memory hint (upstream's direct `p.fit_hint` write).
    pub fn set_fit_hint(&mut self, text: &str) {
        self.fit_hint = text.to_string();
    }

    /// Replace the name with a composed detail (upstream's direct buffer
    /// write in `moe_quant.fileError`), truncated at the same bound.
    pub fn set_name(&mut self, field: &str) {
        *self = Problem::default();
        let _ = self.reject(field);
    }

    /// Record `field` (at most 256 bytes, upstream's buffer) and refuse.
    pub fn reject(&mut self, field: &str) -> UnsupportedQwen4 {
        let at = field
            .char_indices()
            .map(|(i, _)| i)
            .take_while(|i| *i < 256)
            .last()
            .map_or(0, |i| i + field[i..].chars().next().map_or(0, |c| c.len_utf8()));
        self.name = field[..at].to_string();
        UnsupportedQwen4
    }
}

/// A value that must be an object (upstream fields.zig:19 object).
pub fn object(v: &Value, field: &str, p: &mut Problem) -> Result<Object, UnsupportedQwen4> {
    match v {
        Value::Object(o) => Ok(o.clone()),
        _ => Err(p.reject(field)),
    }
}

/// A field that must be a positive integer (upstream fields.zig:22 int).
pub fn int(o: &Object, field: &str, p: &mut Problem) -> Result<usize, UnsupportedQwen4> {
    let Some(v) = o.get(field) else {
        return Err(p.reject(field));
    };
    match v.as_u64() {
        Some(n) if n > 0 => usize::try_from(n).map_err(|_| p.reject(field)),
        _ => Err(p.reject(field)),
    }
}

/// A field that may be absent or null (the default), else a natural
/// number (upstream fields.zig:26 natural).
pub fn natural(
    o: &Object,
    field: &str,
    default: usize,
    p: &mut Problem,
) -> Result<usize, UnsupportedQwen4> {
    let Some(v) = o.get(field) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    match v.as_u64() {
        Some(n) => usize::try_from(n).map_err(|_| p.reject(field)),
        _ => Err(p.reject(field)),
    }
}

/// A finite number, integer or float (upstream fields.zig:32 number).
pub fn number(v: &Value, field: &str, p: &mut Problem) -> Result<f64, UnsupportedQwen4> {
    let x: f64 = match v {
        Value::Number(n) => match n.as_f64() {
            Some(x) => x,
            None => return Err(p.reject(field)),
        },
        _ => return Err(p.reject(field)),
    };
    if x.is_finite() {
        Ok(x)
    } else {
        Err(p.reject(field))
    }
}

/// Whether the value is exactly the wanted string (upstream fields.zig:41
/// word).
pub fn word(v: &Value, want: &str) -> bool {
    v.as_str() == Some(want)
}

/// A boolean field, or the default when absent (upstream fields.zig:45
/// flag).
pub fn flag(
    o: &Object,
    field: &str,
    default: bool,
    p: &mut Problem,
) -> Result<bool, UnsupportedQwen4> {
    let Some(v) = o.get(field) else {
        return Ok(default);
    };
    match v.as_bool() {
        Some(b) => Ok(b),
        None => Err(p.reject(field)),
    }
}

/// A field that, when present, must equal `want` exactly (upstream
/// fields.zig:49 fixed).
pub fn fixed(o: &Object, field: &str, want: &Value, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    let Some(v) = o.get(field) else {
        return Ok(());
    };
    let ok = match want {
        Value::String(s) => word(v, s),
        Value::Bool(b) => v.as_bool() == Some(*b),
        Value::Number(i) => v.as_i64().is_some() && v.as_i64() == i.as_i64(),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(p.reject(field))
    }
}

/// Unknown config keys can alter an architecture. Only explicit metadata
/// is ignored (upstream fields.zig:61 known).
pub fn known(o: &Object, names: &[&str], p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    for key in o.keys() {
        if !names.contains(&key.as_str()) {
            return Err(p.reject(key));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_readers_refuse_by_name_and_pass_the_good_shapes() {
        // upstream carries no test in the file; the walks pin each reader
        let mut p = Problem::new();
        let o = json!({
            "layers": 8,
            "window": 4096,
            "softcap": 30.5,
            "flag": true,
            "kind": "dense",
            "maybe": null,
        });
        let o = o.as_object().unwrap();
        assert_eq!(int(o, "layers", &mut p), Ok(8));
        assert_eq!(int(o, "missing", &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "missing");
        assert_eq!(int(&json!({"x": 0}).as_object().unwrap().clone(), "x", &mut p), Err(UnsupportedQwen4));
        assert_eq!(natural(o, "absent", 7, &mut p), Ok(7));
        assert_eq!(natural(o, "maybe", 9, &mut p), Ok(9));
        assert_eq!(number(o.get("softcap").unwrap(), "softcap", &mut p), Ok(30.5));
        assert_eq!(number(o.get("kind").unwrap(), "kind", &mut p), Err(UnsupportedQwen4));
        assert!(word(o.get("kind").unwrap(), "dense"));
        assert!(!word(o.get("kind").unwrap(), "moe"));
        assert_eq!(flag(o, "flag", false, &mut p), Ok(true));
        assert_eq!(flag(o, "absent", true, &mut p), Ok(true));
        assert_eq!(fixed(o, "kind", &json!("dense"), &mut p), Ok(()));
        assert_eq!(fixed(o, "kind", &json!("moe"), &mut p), Err(UnsupportedQwen4));
        assert_eq!(fixed(o, "absent", &json!(1), &mut p), Ok(()));
        // the object reader and the known-keys gate
        assert!(object(&json!([1]), "cfg", &mut p).is_err());
        assert!(object(&json!({}), "cfg", &mut p).is_ok());
        let allowed: &[&str] = &["layers", "window", "softcap", "flag", "kind", "maybe"];
        assert_eq!(known(o, allowed, &mut p), Ok(()));
        let mut stranger = o.clone();
        stranger.insert("surprise".into(), json!(1));
        assert_eq!(known(&stranger, allowed, &mut p), Err(UnsupportedQwen4));
        assert_eq!(p.name(), "surprise");
        // a long name truncates at the buffer's bound, a char boundary
        let long = "é".repeat(200);
        let _ = p.reject(&long);
        assert!(p.name().len() <= 256 && p.name().chars().all(|c| c == 'é'));
    }
}
