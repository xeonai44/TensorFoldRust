//! Host-safe tokenizer loading with the Qwen2 slow-file fallback.
//!
//! Port of `zig/src/core/tokenizer/tokenizer.zig:391` `loadTokenizer`: a
//! `tokenizer.json` at `path` (or `path` itself when it ends in `.json`) is
//! parsed directly; when that file is absent and `path` is a directory, the
//! Qwen2 slow export (`tokenizer_config.json`, `vocab.json`, `merges.txt`) is
//! converted through `tokenizer_qwen2_slow::converted` and parsed. A missing
//! slow file leaves the original missing-`tokenizer.json` refusal as the
//! answer (`tokenizer.zig:397`).

use std::path::Path;

use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokenizer_qwen2_slow;

/// What [`load`] can refuse, named as upstream's `loadTokenizer` errors are.
#[derive(Debug)]
pub enum LoadError {
    /// No `tokenizer.json` (and no convertible slow files, or a `.json` path
    /// that does not exist).
    FileNotFound,
    /// The slow `tokenizer_config.json` names a class other than Qwen2.
    UnsupportedModel,
    /// A malformed tokenizer file or image.
    InvalidTokenizer,
    /// A slow merge names a token absent from `vocab.json`.
    MissingMergeToken,
    /// A slow `added_tokens_decoder` key is not a plain decimal id.
    InvalidAddedTokenId,
    /// A direct tokenizer.json parse failure, keeping the crate's message.
    Tokenizer(TokenizerError),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::FileNotFound => f.write_str("FileNotFound"),
            LoadError::UnsupportedModel => f.write_str("UnsupportedModel"),
            LoadError::InvalidTokenizer => f.write_str("InvalidTokenizer"),
            LoadError::MissingMergeToken => f.write_str("MissingMergeToken"),
            LoadError::InvalidAddedTokenId => f.write_str("InvalidAddedTokenId"),
            LoadError::Tokenizer(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for LoadError {}

/// Parses tokenizer.json bytes with the serving tokenizer.
///
/// Upstream parses the converted bytes with `tokenizer.parse`; the port's
/// serving tokenizer is the `tokenizers` crate (ADR-003), which exposes the
/// same parse-from-bytes entry point.
///
/// # Errors
/// [`TokenizerError::Parse`] for malformed tokenizer.json text.
pub fn from_json(json: &str) -> Result<Tokenizer, TokenizerError> {
    let inner = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .map_err(|error| TokenizerError::Parse(error.to_string()))?;
    Ok(Tokenizer::for_tests(inner))
}

/// Loads `path/tokenizer.json`, or `path` itself when it names a `.json`
/// file, falling back to a Qwen2 slow export when `tokenizer.json` is absent.
///
/// Upstream: `tokenizer.zig:391  pub fn loadTokenizer`.
///
/// # Errors
/// [`LoadError`] carrying the direct parse failure or the slow converter's
/// named refusal; a missing slow input file returns [`LoadError::FileNotFound`]
/// for the absent `tokenizer.json`, as upstream returns its original error.
pub fn load(path: &Path) -> Result<Tokenizer, LoadError> {
    match Tokenizer::open(path) {
        Ok(tokenizer) => Ok(tokenizer),
        Err(TokenizerError::Parse(message)) => {
            Err(LoadError::Tokenizer(TokenizerError::Parse(message)))
        }
        Err(TokenizerError::Open(_)) => {
            if path
                .extension()
                .is_some_and(|extension| extension == "json")
            {
                return Err(LoadError::FileNotFound);
            }
            match tokenizer_qwen2_slow::converted(path) {
                Ok(converted) => from_json(&converted).map_err(LoadError::Tokenizer),
                Err(tokenizer_qwen2_slow::Error::InvalidTokenizer) => {
                    Err(LoadError::InvalidTokenizer)
                }
                Err(tokenizer_qwen2_slow::Error::UnsupportedModel) => {
                    Err(LoadError::UnsupportedModel)
                }
                Err(tokenizer_qwen2_slow::Error::MissingMergeToken) => {
                    Err(LoadError::MissingMergeToken)
                }
                Err(tokenizer_qwen2_slow::Error::InvalidAddedTokenId) => {
                    Err(LoadError::InvalidAddedTokenId)
                }
                Err(tokenizer_qwen2_slow::Error::Io(error))
                    if error.kind() == std::io::ErrorKind::NotFound =>
                {
                    Err(LoadError::FileNotFound)
                }
                Err(tokenizer_qwen2_slow::Error::Io(error)) => Err(LoadError::Tokenizer(
                    TokenizerError::Parse(error.to_string()),
                )),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const VOCAB: &[u8] = include_bytes!("fixtures/qwen2_slow/vocab.json");
    const MERGES: &[u8] = include_bytes!("fixtures/qwen2_slow/merges.txt");
    const CONFIG: &[u8] = include_bytes!("fixtures/qwen2_slow/tokenizer_config.json");
    const GOLDEN: &[u8] = include_bytes!("fixtures/qwen2_slow/golden.json");

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let path = std::env::temp_dir().join(format!(
                "tf-qwen2-slow-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write(dir: &Path, name: &str, bytes: &[u8]) {
        std::fs::write(dir.join(name), bytes).expect("write");
    }

    /// Mirrors `tokenizer_test.zig:381` "a Qwen2 slow tokenizer's files convert
    /// as transformers' Qwen2Converter does": the converted slow export and the
    /// golden tokenizer.json encode the same five texts, agree on the special
    /// id and decode the special + "the" ids back to the source spelling.
    #[test]
    fn a_qwen2_slow_tokenizers_files_convert_as_transformers_qwen2_converter_does() {
        let tmp = TempDir::new("golden");
        write(tmp.path(), "vocab.json", VOCAB);
        write(tmp.path(), "merges.txt", MERGES);
        write(tmp.path(), "tokenizer_config.json", CONFIG);
        write(tmp.path(), "golden.json", GOLDEN);
        let slow = load(tmp.path()).expect("converted slow tokenizer");
        let golden_path = tmp.path().join("golden.json");
        let golden = load(&golden_path).expect("golden tokenizer.json");
        for text in [
            "the world",
            " hello",
            "the  world",
            "<|endoftext|>the",
            "a<|endoftext|>b",
        ] {
            let got = slow.encode(text);
            let want = golden.encode(text);
            assert_eq!(got, want, "{text}");
        }
        assert_eq!(slow.special_token_id("<|endoftext|>"), Some(266));
        assert_eq!(golden.special_token_id("<|endoftext|>"), Some(266));
        assert_eq!(slow.decode(&[266, 107, 258]), "<|endoftext|>the");
    }

    /// Mirrors `tokenizer_test.zig:415`: a Qwen2 slow tokenizer refuses a vocab
    /// that is not an object.
    #[test]
    fn a_qwen2_slow_tokenizer_refuses_a_vocab_that_is_not_an_object() {
        let tmp = TempDir::new("bad-vocab");
        write(
            tmp.path(),
            "tokenizer_config.json",
            b"{\"tokenizer_class\":\"Qwen2Tokenizer\"}",
        );
        write(tmp.path(), "vocab.json", b"[]");
        write(tmp.path(), "merges.txt", b"");
        assert!(matches!(
            tokenizer_qwen2_slow::converted(tmp.path()),
            Err(tokenizer_qwen2_slow::Error::InvalidTokenizer)
        ));
        assert!(matches!(load(tmp.path()), Err(LoadError::InvalidTokenizer)));
    }

    /// Mirrors `tokenizer_test.zig:427`: a Qwen2 slow tokenizer refuses a merge
    /// naming a missing token.
    #[test]
    fn a_qwen2_slow_tokenizer_refuses_a_merge_naming_a_missing_token() {
        let tmp = TempDir::new("missing-merge");
        write(
            tmp.path(),
            "tokenizer_config.json",
            b"{\"tokenizer_class\":\"Qwen2Tokenizer\"}",
        );
        write(tmp.path(), "vocab.json", b"{\"a\":0,\"b\":1}");
        write(tmp.path(), "merges.txt", b"a c\n");
        assert!(matches!(
            tokenizer_qwen2_slow::converted(tmp.path()),
            Err(tokenizer_qwen2_slow::Error::MissingMergeToken)
        ));
        assert!(matches!(
            load(tmp.path()),
            Err(LoadError::MissingMergeToken)
        ));
    }

    /// Mirrors `tokenizer_test.zig:439`: a Qwen2 slow tokenizer refuses another
    /// tokenizer class before reading vocab and merges.
    #[test]
    fn a_qwen2_slow_tokenizer_refuses_another_tokenizer_class_before_reading_vocab_and_merges() {
        let tmp = TempDir::new("class");
        write(
            tmp.path(),
            "tokenizer_config.json",
            b"{\"tokenizer_class\":\"LlamaTokenizer\"}",
        );
        assert!(matches!(
            tokenizer_qwen2_slow::converted(tmp.path()),
            Err(tokenizer_qwen2_slow::Error::UnsupportedModel)
        ));
        assert!(matches!(load(tmp.path()), Err(LoadError::UnsupportedModel)));
    }

    /// Mirrors `tokenizer_test.zig:449`: a Qwen2 slow tokenizer writes an added
    /// token id as a JSON integer; "+5" and "1_0" are refused, not parsed.
    #[test]
    fn a_qwen2_slow_tokenizer_writes_an_added_token_id_as_a_json_integer() {
        for bad in ["+5", "1_0"] {
            let tmp = TempDir::new("added-id");
            let config = format!(
                "{{\"tokenizer_class\":\"Qwen2Tokenizer\",\"added_tokens_decoder\":{{\"{bad}\":{{\"content\":\"<|end|>\",\"special\":true}}}}}}"
            );
            write(tmp.path(), "tokenizer_config.json", config.as_bytes());
            write(tmp.path(), "vocab.json", b"{\"a\":0}");
            write(tmp.path(), "merges.txt", b"");
            assert!(matches!(
                tokenizer_qwen2_slow::converted(tmp.path()),
                Err(tokenizer_qwen2_slow::Error::InvalidAddedTokenId)
            ));
            assert!(matches!(
                load(tmp.path()),
                Err(LoadError::InvalidAddedTokenId)
            ));
        }
    }

    /// Port-added: the loader seam keeps direct `.json` paths and missing files
    /// as `FileNotFound`, and a slow directory whose `tokenizer_config.json` is
    /// absent answers with the original missing-`tokenizer.json` refusal.
    #[test]
    fn the_fallback_seam_preserves_missing_and_direct_path_refusals() {
        let tmp = TempDir::new("seam");
        let missing = tmp.path().join("nowhere.json");
        assert!(matches!(load(&missing), Err(LoadError::FileNotFound)));
        assert!(matches!(load(tmp.path()), Err(LoadError::FileNotFound)));
        write(tmp.path(), "tokenizer.json", GOLDEN);
        let direct = load(&tmp.path().join("tokenizer.json")).expect("direct json");
        assert!(direct.vocab_size() > 0);
        assert_eq!(direct.special_token_id("<|endoftext|>"), Some(266));
        assert!(matches!(
            from_json("{not json"),
            Err(TokenizerError::Parse(_))
        ));
    }
}
