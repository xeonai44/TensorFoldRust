//! Validated checkpoint EOS ids shared by family runners and the native HTTP
//! tokenizer.
//!
//! Port of `zig/src/core/tokenizer/eos.zig` (158 lines). Allocation never
//! fails in the port (Rust aborts instead), so the error sets carry only the
//! refusals.

use serde_json::Value;

/// One family's EOS rule: whether nested arrays hold more ids, the most ids,
/// and whether none is refused (eos.zig:12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub nested: bool,
    pub max: Option<usize>,
    pub required: bool,
}

/// `resolve`'s rule (eos.zig:19).
pub const SERVED: Policy = Policy {
    nested: false,
    max: None,
    required: false,
};

/// Qwen 3.5's rule: nested ids, at most 8, at least one (eos.zig:21).
pub const QWEN35: Policy = Policy {
    nested: true,
    max: Some(8),
    required: true,
};

/// The buffer reader's refusals (eos.zig:24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferError {
    BadEos,
    BadEosValue,
    TooManyEos,
    MissingEos,
}

impl std::fmt::Display for BufferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BufferError::BadEos => "BadEos",
            BufferError::BadEosValue => "BadEosValue",
            BufferError::TooManyEos => "TooManyEos",
            BufferError::MissingEos => "MissingEos",
        })
    }
}

impl std::error::Error for BufferError {}

/// `resolve` and `merge` name every refusal BadEos (eos.zig:27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServedError {
    BadEos,
}

impl std::fmt::Display for ServedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadEos")
    }
}

impl std::error::Error for ServedError {}

fn served_error(e: BufferError) -> ServedError {
    match e {
        BufferError::BadEos | BufferError::BadEosValue => ServedError::BadEos,
        BufferError::TooManyEos | BufferError::MissingEos => {
            unreachable!("the served policy sets no most ids and requires none")
        }
    }
}

/// An id below the vocabulary, not already in `out` (eos.zig:6 appendId).
///
/// # Errors
/// [`BufferError::BadEos`] for an id at or past the vocabulary.
pub fn append_id(out: &mut Vec<u32>, id: u32, vocab: usize) -> Result<(), BufferError> {
    if id as usize >= vocab {
        return Err(BufferError::BadEos);
    }
    if !out.contains(&id) {
        out.push(id);
    }
    Ok(())
}

/// The ids being gathered, into a fixed bound (collect) or a vector
/// (resolve, merge) (eos.zig:37 Ids).
struct Ids {
    list: Vec<u32>,
    /// The fixed buffer's length; none when the list grows.
    fixed: Option<usize>,
    policy: Policy,
    vocab: usize,
}

impl Ids {
    fn id(&mut self, n: i64) -> Result<(), BufferError> {
        let v = u32::try_from(n).map_err(|_| BufferError::BadEosValue)?;
        if v as usize >= self.vocab {
            return Err(BufferError::BadEos);
        }
        if self.list.contains(&v) {
            return Ok(());
        }
        if let Some(m) = self.policy.max
            && self.list.len() == m
        {
            return Err(BufferError::TooManyEos);
        }
        if let Some(len) = self.fixed
            && self.list.len() == len
        {
            return Err(BufferError::TooManyEos);
        }
        self.list.push(v);
        Ok(())
    }

    fn add(&mut self, v: &Value, in_array: bool) -> Result<(), BufferError> {
        match v {
            Value::Null => Ok(()),
            Value::Number(n) => {
                let n = n.as_i64().ok_or(BufferError::BadEosValue)?;
                self.id(n)
            }
            Value::Array(items) => {
                if in_array && !self.policy.nested {
                    return Err(BufferError::BadEosValue);
                }
                for item in items {
                    self.add(item, true)?;
                }
                Ok(())
            }
            _ => Err(BufferError::BadEosValue),
        }
    }

    /// A document's `eos_token_id`; a null document is none, any other
    /// non-object is refused (eos.zig:65).
    fn field(&mut self, doc: &Value) -> Result<(), BufferError> {
        if doc.is_null() {
            return Ok(());
        }
        let Some(object) = doc.as_object() else {
            return Err(BufferError::BadEosValue);
        };
        if let Some(v) = object.get("eos_token_id") {
            self.add(v, false)?;
        }
        Ok(())
    }

    /// One rule for every family: the root's ids, text_config's only when the
    /// root gave none, then generation's (eos.zig:72).
    fn gather(
        &mut self,
        root: &Value,
        text: &Value,
        generation: &Value,
    ) -> Result<(), BufferError> {
        self.field(root)?;
        if self.list.is_empty() {
            self.field(text)?;
        }
        self.field(generation)?;
        if self.policy.required && self.list.is_empty() {
            return Err(BufferError::MissingEos);
        }
        Ok(())
    }
}

/// `policy`'s ids below `vocab` into `out`, each once; `out` holds at least
/// `policy.max` ids (eos.zig:81 collect).
///
/// # Errors
/// The policy's refusals.
pub fn collect<'a>(
    out: &'a mut [u32],
    policy: Policy,
    root: &Value,
    text: &Value,
    generation: &Value,
    vocab: usize,
) -> Result<&'a [u32], BufferError> {
    assert!(policy.max.is_none_or(|m| out.len() >= m));
    let mut s = Ids {
        list: Vec::with_capacity(out.len()),
        fixed: Some(out.len()),
        policy,
        vocab,
    };
    s.gather(root, text, generation)?;
    out[..s.list.len()].copy_from_slice(&s.list);
    Ok(&out[..s.list.len()])
}

fn valid_vocab(vocab: usize) -> Result<(), BufferError> {
    if vocab == 0 || vocab - 1 > u32::MAX as usize {
        return Err(BufferError::BadEos);
    }
    Ok(())
}

/// The text model's declared vocabulary also bounds ids, even when a
/// tokenizer adds higher numbered tokens (eos.zig:96 vocabulary).
///
/// # Errors
/// [`BufferError::BadEos`] for an empty vocabulary, one past u32, or a
/// malformed declared size.
pub fn vocabulary(model: &Value, tokenizer_vocab: usize) -> Result<usize, BufferError> {
    valid_vocab(tokenizer_vocab)?;
    if model.is_null() {
        return Ok(tokenizer_vocab);
    }
    let Some(object) = model.as_object() else {
        return Err(BufferError::BadEos);
    };
    let text = match object.get("text_config") {
        Some(v) if v.is_object() => v,
        _ => model,
    };
    let Some(value) = text.get("vocab_size").or_else(|| object.get("vocab_size")) else {
        return Ok(tokenizer_vocab);
    };
    let Some(declared) = value.as_u64() else {
        return Err(BufferError::BadEos);
    };
    let declared = usize::try_from(declared).map_err(|_| BufferError::BadEos)?;
    valid_vocab(declared)?;
    Ok(tokenizer_vocab.min(declared))
}

/// Model ids by the [`SERVED`] policy, the root's before text_config's, then
/// every declared generation EOS (eos.zig:109 resolve).
///
/// # Errors
/// [`ServedError::BadEos`] for a malformed id or document.
pub fn resolve(model: &Value, generation: &Value, vocab: usize) -> Result<Vec<u32>, ServedError> {
    let bound = vocabulary(model, vocab).map_err(served_error)?;
    let text = if model.is_object() {
        model.get("text_config").unwrap_or(&Value::Null)
    } else {
        &Value::Null
    };
    let mut s = Ids {
        list: Vec::new(),
        fixed: None,
        policy: SERVED,
        vocab: bound,
    };
    s.gather(model, text, generation).map_err(served_error)?;
    Ok(s.list)
}

/// Add generation EOS to an already parsed family's ids with the same
/// validation and deduplication (eos.zig:119 merge).
///
/// # Errors
/// [`ServedError::BadEos`] for a bad vocabulary, id or document.
pub fn merge(initial: &[u32], generation: &Value, vocab: usize) -> Result<Vec<u32>, ServedError> {
    valid_vocab(vocab).map_err(served_error)?;
    let mut s = Ids {
        list: Vec::new(),
        fixed: None,
        policy: SERVED,
        vocab,
    };
    for id in initial {
        append_id(&mut s.list, *id, vocab).map_err(served_error)?;
    }
    s.field(generation).map_err(served_error)?;
    Ok(s.list)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &str) -> Value {
        serde_json::from_str(text).expect("the walk passes JSON")
    }

    /// Upstream's walk (eos.zig:128): checkpoint EOS merges declared pad EOS
    /// but never infers an undeclared pad.
    #[test]
    fn the_checkpoint_eos_merges_a_declared_pad_but_never_infers_one() {
        let model = json(r#"{"eos_token_id":127906,"pad_token_id":127901}"#);
        let generation = json(r#"{"eos_token_id":[127906,null,127901]}"#);
        let direct = resolve(&model, &generation, 128000).unwrap();
        let initial = resolve(&model, &Value::Null, 128000).unwrap();
        assert_eq!(initial, [127906]);
        assert_eq!(direct, [127906, 127901]);
        assert_eq!(merge(&initial, &generation, 128000).unwrap(), direct);
    }

    /// Upstream's walk (eos.zig:145): the nested fallback resolves, and an
    /// invalid explicit id refuses before any cast.
    #[test]
    fn the_nested_fallback_resolves_and_bad_ids_refuse() {
        let nested = json(r#"{"text_config":{"eos_token_id":7}}"#);
        assert_eq!(resolve(&nested, &Value::Null, 8).unwrap(), [7]);
        for bad in ["-1", "8", "4294967296", "true", "1.0", "\"7\"", "[7,false]"] {
            let doc = json(&format!("{{\"eos_token_id\":{bad}}}"));
            assert_eq!(
                resolve(&Value::Null, &doc, 8),
                Err(ServedError::BadEos),
                "{bad}"
            );
        }
        assert_eq!(
            resolve(&Value::Null, &Value::Bool(true), 8),
            Err(ServedError::BadEos)
        );
        // the model's declared vocabulary bounds the ids
        let narrow = json(r#"{"vocab_size":4,"eos_token_id":7}"#);
        assert_eq!(resolve(&narrow, &Value::Null, 8), Err(ServedError::BadEos));
    }

    /// The qwen3.5 policy refuses an empty set, takes nested ids and at most
    /// eight, and a fixed buffer refuses past its end (eos.zig:12-24).
    #[test]
    fn the_qwen35_policy_requires_ids_bounds_them_and_takes_nesting() {
        let mut out = [0u32; 8];
        let empty = json("{}");
        assert_eq!(
            collect(&mut out, QWEN35, &empty, &empty, &empty, 8),
            Err(BufferError::MissingEos)
        );
        let nested = json(r#"{"eos_token_id":[[1,2],[3]]}"#);
        assert_eq!(
            collect(&mut out, QWEN35, &nested, &empty, &empty, 8).unwrap(),
            [1, 2, 3]
        );
        let flat = json(r#"{"eos_token_id":[1,2]}"#);
        assert_eq!(
            collect(&mut out, SERVED, &flat, &empty, &empty, 8).unwrap(),
            [1, 2]
        );
        // the served policy refuses a nested array
        let deep = json(r#"{"eos_token_id":[[1]]}"#);
        assert_eq!(
            collect(&mut out, SERVED, &deep, &empty, &empty, 8),
            Err(BufferError::BadEosValue)
        );
        // nine ids exceed the policy's eight
        let nine = json(r#"{"eos_token_id":[1,2,3,4,5,6,7,8,9]}"#);
        assert_eq!(
            collect(&mut out, QWEN35, &nine, &empty, &empty, 100),
            Err(BufferError::TooManyEos)
        );
        // a short fixed buffer refuses too
        let mut short = [0u32; 2];
        let three = json(r#"{"eos_token_id":[1,2,3]}"#);
        assert_eq!(
            collect(&mut short, SERVED, &three, &empty, &empty, 8),
            Err(BufferError::TooManyEos)
        );
    }
}
