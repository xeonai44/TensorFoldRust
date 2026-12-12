//! The tokenizer.json a Qwen2 checkpoint ships when it has only a slow
//! tokenizer's files.
//!
//! Port of `zig/src/core/tokenizer/qwen2_slow.zig` (100 lines).

use serde_json::Value;
use std::path::Path;

/// The converter's refusals (upstream's error set plus the IO).
#[derive(Debug)]
pub enum Error {
    InvalidTokenizer,
    UnsupportedModel,
    MissingMergeToken,
    InvalidAddedTokenId,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidTokenizer => "InvalidTokenizer",
            Error::UnsupportedModel => "UnsupportedModel",
            Error::MissingMergeToken => "MissingMergeToken",
            Error::InvalidAddedTokenId => "InvalidAddedTokenId",
            Error::Io(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

fn quote(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

/// Reads `dir`'s config, vocab and merges, and writes the tokenizer.json they
/// describe.
///
/// Upstream: `qwen2_slow.zig:8  pub fn converted`.
///
/// # Errors
/// The files' own errors, [`Error::InvalidTokenizer`] for a malformed input,
/// [`Error::UnsupportedModel`] for another tokenizer class, and
/// [`Error::MissingMergeToken`]/[`Error::InvalidAddedTokenId`] for bad entries.
pub fn converted(dir: &Path) -> Result<String, Error> {
    let config_text = std::fs::read(dir.join("tokenizer_config.json"))?;
    let config: Value =
        serde_json::from_slice(&config_text).map_err(|_| Error::InvalidTokenizer)?;
    let Value::Object(config) = &config else {
        return Err(Error::InvalidTokenizer);
    };
    let Some(class) = config.get("tokenizer_class") else {
        return Err(Error::InvalidTokenizer);
    };
    match class {
        Value::String(s) if s.starts_with("Qwen2Tokenizer") => {}
        _ => return Err(Error::UnsupportedModel),
    }
    let vocab_text = std::fs::read(dir.join("vocab.json"))?;
    let merges = std::fs::read(dir.join("merges.txt"))?;
    let vocab = parse_vocab(&vocab_text)?;
    let vocab = vocab.as_object().expect("an object");
    let mut out = String::new();
    out.push_str("{\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{");
    for (i, (key, value)) in vocab.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&quote(key));
        out.push_str(&format!(":{}", id_of(value)?));
    }
    out.push_str("},\"merges\":[");
    let merges = std::str::from_utf8(&merges).map_err(|_| Error::InvalidTokenizer)?;
    let mut first = true;
    for raw in merges.split('\n') {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        let space = line.find(' ').ok_or(Error::InvalidTokenizer)?;
        let left = &line[..space];
        let right = &line[space + 1..];
        if right.is_empty() || right.contains(' ') {
            return Err(Error::InvalidTokenizer);
        }
        if !vocab.contains_key(left) || !vocab.contains_key(right) {
            return Err(Error::MissingMergeToken);
        }
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(&quote(line));
    }
    out.push_str("]},\"added_tokens\":[");
    if let Some(Value::Object(added)) = config.get("added_tokens_decoder") {
        for (n, (key, value)) in added.iter().enumerate() {
            let Value::Object(o) = value else {
                return Err(Error::InvalidTokenizer);
            };
            let Some(Value::String(content)) = o.get("content") else {
                return Err(Error::InvalidTokenizer);
            };
            let id = parse_added_id(key)?;
            if n > 0 {
                out.push(',');
            }
            out.push_str(&format!("{{\"id\":{id},\"content\":"));
            out.push_str(&quote(content));
            for flag in ["single_word", "lstrip", "rstrip", "normalized", "special"] {
                let on = matches!(o.get(flag), Some(Value::Bool(true)));
                out.push_str(&format!(
                    ",\"{flag}\":{}",
                    if on { "true" } else { "false" }
                ));
            }
            out.push('}');
        }
    }
    out.push_str("],\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
    out.push_str(&quote("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"));
    out.push_str("},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":false,\"use_regex\":true},\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true}}");
    Ok(out)
}

fn parse_vocab(text: &[u8]) -> Result<Value, Error> {
    let parsed: Value = serde_json::from_slice(text).map_err(|_| Error::InvalidTokenizer)?;
    let Value::Object(o) = &parsed else {
        return Err(Error::InvalidTokenizer);
    };
    for value in o.values() {
        let _ = id_of(value)?;
    }
    Ok(parsed)
}

fn id_of(value: &Value) -> Result<u32, Error> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .filter(|i| *i >= 0)
            .and_then(|i| u32::try_from(i).ok())
            .ok_or(Error::InvalidTokenizer),
        _ => Err(Error::InvalidTokenizer),
    }
}

fn parse_added_id(text: &str) -> Result<u32, Error> {
    if text.is_empty() || !text.bytes().all(|c| c.is_ascii_digit()) {
        return Err(Error::InvalidAddedTokenId);
    }
    text.parse().map_err(|_| Error::InvalidAddedTokenId)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen2-slow-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn write(dir: &Path, name: &str, bytes: &[u8]) {
        let mut f = std::fs::File::create(dir.join(name)).expect("file");
        f.write_all(bytes).expect("write");
    }

    /// Upstream has no walk for the converter; this one converts a small slow
    /// tokenizer and parses the result back.
    #[test]
    fn the_slow_tokenizer_converts() {
        let dir = temp("ok");
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Qwen2TokenizerFast","added_tokens_decoder":{"0":{"content":"<pad>","special":true},"1":{"content":"<eos>","lstrip":true}}}"#,
        );
        write(&dir, "vocab.json", br#"{"a":0,"b":1,"ab":2}"#);
        write(&dir, "merges.txt", b"#version: 0.2\na b\n");
        let out = converted(&dir).expect("converted");
        let doc: Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(doc["model"]["type"], "BPE");
        assert_eq!(doc["model"]["vocab"]["ab"], 2);
        assert_eq!(doc["model"]["merges"], serde_json::json!(["a b"]));
        assert_eq!(doc["added_tokens"][0]["id"], 0);
        assert_eq!(doc["added_tokens"][0]["content"], "<pad>");
        assert_eq!(doc["added_tokens"][0]["special"], true);
        assert_eq!(doc["added_tokens"][0]["single_word"], false);
        assert_eq!(doc["added_tokens"][1]["lstrip"], true);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Upstream has no walk for the refusals; this one pins them.
    #[test]
    fn the_refusals_are_named() {
        let dir = temp("bad");
        write(&dir, "vocab.json", br#"{"a":0,"b":1}"#);
        write(&dir, "merges.txt", b"a b\n");
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Llama"}"#,
        );
        assert!(matches!(converted(&dir), Err(Error::UnsupportedModel)));
        write(&dir, "tokenizer_config.json", br#"{}"#);
        assert!(matches!(converted(&dir), Err(Error::InvalidTokenizer)));
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
        );
        write(&dir, "merges.txt", b"a c\n");
        assert!(matches!(converted(&dir), Err(Error::MissingMergeToken)));
        write(&dir, "merges.txt", b"a b c\n");
        assert!(matches!(converted(&dir), Err(Error::InvalidTokenizer)));
        write(&dir, "merges.txt", b"a b\n");
        write(&dir, "vocab.json", br#"{"a":-1,"b":1}"#);
        assert!(matches!(converted(&dir), Err(Error::InvalidTokenizer)));
        write(&dir, "vocab.json", br#"{"a":0,"b":1}"#);
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Qwen2Tokenizer","added_tokens_decoder":{"x":{"content":"<x>"}}}"#,
        );
        assert!(matches!(converted(&dir), Err(Error::InvalidAddedTokenId)));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
