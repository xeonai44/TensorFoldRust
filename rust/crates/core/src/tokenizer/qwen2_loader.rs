//! Multi-file tokenizer loading fallback: `path/tokenizer.json`, or `path`
//! itself when it names a `.json` file, and a Qwen2 slow export converted on
//! demand when no `tokenizer.json` exists.
//!
//! Port of `zig/src/core/tokenizer/tokenizer.zig:392  pub fn loadTokenizer`
//! (plus the Qwen2 slow converter already mirrored in
//! `tokenizer_qwen2_slow.rs` from `qwen2_slow.zig:8  converted`).
//! The crate-backed `Tokenizer::open` remains the direct path (ADR-003); this
//! module adds the multi-file fallback as a separate host entry point without
//! changing the existing `tokenizer.rs` API.

use std::path::Path;

use crate::tokenizer::Tokenizer;
use crate::tokenizer_qwen2_slow as qwen2_slow;
use crate::tokenizer_qwen2_slow::Error as ConvertError;

/// Errors from [`load_tokenizer`]: the slow converter's named refusals plus
/// the direct file's IO/parse failures (`tokenizer.zig:392`'s error union).
#[derive(Debug)]
pub enum LoadError {
    InvalidTokenizer,
    UnsupportedModel,
    MissingMergeToken,
    InvalidAddedTokenId,
    Io(std::io::Error),
    Parse(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::InvalidTokenizer => f.write_str("InvalidTokenizer"),
            LoadError::UnsupportedModel => f.write_str("UnsupportedModel"),
            LoadError::MissingMergeToken => f.write_str("MissingMergeToken"),
            LoadError::InvalidAddedTokenId => f.write_str("InvalidAddedTokenId"),
            LoadError::Io(e) => e.fmt(f),
            LoadError::Parse(message) => write!(f, "tokenizer.json: {message}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}

impl From<ConvertError> for LoadError {
    fn from(e: ConvertError) -> Self {
        match e {
            ConvertError::InvalidTokenizer => LoadError::InvalidTokenizer,
            ConvertError::UnsupportedModel => LoadError::UnsupportedModel,
            ConvertError::MissingMergeToken => LoadError::MissingMergeToken,
            ConvertError::InvalidAddedTokenId => LoadError::InvalidAddedTokenId,
            ConvertError::Io(e) => LoadError::Io(e),
        }
    }
}

fn parse_bytes(bytes: &[u8]) -> Result<Tokenizer, LoadError> {
    let inner =
        tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| LoadError::Parse(e.to_string()))?;
    Ok(Tokenizer::for_tests(inner))
}

/// Loads `path/tokenizer.json`, or `path` itself when it ends in `.json`; on a
/// missing `tokenizer.json` (never on a direct `.json` path) converts a Qwen2
/// slow export from `path` and parses the result.
///
/// Upstream: `tokenizer.zig:392  loadTokenizer`.
///
/// # Errors
/// The direct file's IO/parse errors, or the slow converter's own refusals.
/// A missing file consulted while converting (for example `vocab.json`) maps
/// back to the original `tokenizer.json` read error, matching upstream line
/// 397's `if (f == error.FileNotFound) e else f`.
pub fn load_tokenizer(path: &Path) -> Result<Tokenizer, LoadError> {
    let direct = path.to_string_lossy().ends_with(".json");
    let file = if direct {
        path.to_path_buf()
    } else {
        path.join("tokenizer.json")
    };
    match std::fs::read(&file) {
        Ok(bytes) => parse_bytes(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !direct => {
            match qwen2_slow::converted(path) {
                Ok(converted) => parse_bytes(converted.as_bytes()),
                Err(ConvertError::Io(f)) if f.kind() == std::io::ErrorKind::NotFound => {
                    Err(LoadError::Io(e))
                }
                Err(other) => Err(other.into()),
            }
        }
        Err(e) => Err(LoadError::Io(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tf-qwen2-loader-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn write(dir: &Path, name: &str, bytes: &[u8]) {
        std::fs::write(dir.join(name), bytes).expect("write");
    }

    /// Mirrors `tokenizer_test.zig:381` "a Qwen2 slow tokenizer's files convert
    /// as transformers' Qwen2Converter does": the four byte-identical fixture
    /// files sit in `fixtures/qwen2_slow/` with no `tokenizer.json`, so loading
    /// the directory exercises the slow fallback while `golden.json` loads
    /// directly; the five texts encode identically, the special id is 266 in
    /// both and the decode keeps the added marker.
    #[test]
    fn qwen2_slow_fixture_files_convert_as_transformers_converter_does() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tokenizer/fixtures/qwen2_slow");
        let slow = load_tokenizer(&dir).expect("slow export converts");
        let golden = load_tokenizer(&dir.join("golden.json")).expect("golden loads");
        for text in [
            "the world",
            " hello",
            "the  world",
            "<|endoftext|>the",
            "a<|endoftext|>b",
        ] {
            assert_eq!(slow.encode(text), golden.encode(text), "{text:?}");
        }
        assert_eq!(slow.special_token_id("<|endoftext|>"), Some(266));
        assert_eq!(golden.special_token_id("<|endoftext|>"), Some(266));
        assert_eq!(slow.decode(&[266, 107, 258]), "<|endoftext|>the");
    }

    /// Mirrors `tokenizer_test.zig:415`.
    #[test]
    fn qwen2_slow_refuses_a_vocab_that_is_not_an_object() {
        let dir = temp("vocab-array");
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
        );
        write(&dir, "vocab.json", b"[]");
        write(&dir, "merges.txt", b"");
        assert!(matches!(
            qwen2_slow::converted(&dir),
            Err(ConvertError::InvalidTokenizer)
        ));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Mirrors `tokenizer_test.zig:427`.
    #[test]
    fn qwen2_slow_refuses_a_merge_naming_a_missing_token() {
        let dir = temp("missing-merge");
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
        );
        write(&dir, "vocab.json", br#"{"a":0,"b":1}"#);
        write(&dir, "merges.txt", b"a c\n");
        assert!(matches!(
            qwen2_slow::converted(&dir),
            Err(ConvertError::MissingMergeToken)
        ));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Mirrors `tokenizer_test.zig:439`: the class is refused before
    /// `vocab.json`/`merges.txt` are read, so only the config file exists.
    #[test]
    fn qwen2_slow_refuses_another_tokenizer_class_before_reading_vocab_and_merges() {
        let dir = temp("other-class");
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"LlamaTokenizer"}"#,
        );
        assert!(matches!(
            qwen2_slow::converted(&dir),
            Err(ConvertError::UnsupportedModel)
        ));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Mirrors `tokenizer_test.zig:449`: `+5` and `1_0` are not JSON integer
    /// spellings for an added token id.
    #[test]
    fn qwen2_slow_writes_an_added_token_id_as_a_json_integer() {
        for bad in ["+5", "1_0"] {
            let dir = temp(&format!("added-id-{}", bad.replace('+', "plus")));
            let config = format!(
                "{{\"tokenizer_class\":\"Qwen2Tokenizer\",\"added_tokens_decoder\":{{\"{bad}\":{{\"content\":\"<|end|>\",\"special\":true}}}}}}"
            );
            write(&dir, "tokenizer_config.json", config.as_bytes());
            write(&dir, "vocab.json", br#"{"a":0}"#);
            write(&dir, "merges.txt", b"");
            assert!(
                matches!(
                    qwen2_slow::converted(&dir),
                    Err(ConvertError::InvalidAddedTokenId)
                ),
                "{bad}"
            );
            std::fs::remove_dir_all(&dir).expect("cleanup");
        }
    }

    /// Port-added: direct `.json` misses do not convert; malformed direct
    /// JSON is a parse refusal; missing slow files map back to the original
    /// `tokenizer.json` NotFound; converter refusals surface by name.
    #[test]
    fn load_tokenizer_propagates_direct_parse_and_conversion_errors() {
        let dir = temp("errors");
        assert!(matches!(
            load_tokenizer(&dir.join("nowhere.json")),
            Err(LoadError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound
        ));
        assert!(matches!(
            load_tokenizer(&dir),
            Err(LoadError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound
        ));
        write(&dir, "tokenizer.json", b"not json");
        assert!(matches!(load_tokenizer(&dir), Err(LoadError::Parse(_))));
        std::fs::remove_file(dir.join("tokenizer.json")).expect("remove");
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Llama"}"#,
        );
        assert!(matches!(
            load_tokenizer(&dir),
            Err(LoadError::UnsupportedModel)
        ));
        write(
            &dir,
            "tokenizer_config.json",
            br#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
        );
        assert!(matches!(
            load_tokenizer(&dir),
            Err(LoadError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound
        ));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
