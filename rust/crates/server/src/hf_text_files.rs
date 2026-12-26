//! A checkpoint folder's text files: its JSON documents, the tokenizer they
//! configure and its special tokens.
//!
//! Port of `zig/src/server/hf_text_files.zig` (150 lines).
//!
//! # Port gaps
//!
//! * **Qwen2 slow conversion** — `qwen2_slow.converted` (qwen2_slow.zig:8) is
//!   still called, so a missing `tokenizer_config.json`, a `Qwen4Tokenizer`
//!   class and malformed slow files produce the same `FileNotFound`,
//!   `UnsupportedModel`, etc. as upstream. Parsing the converter's returned
//!   JSON text is not wired: `tensorfold_core::Tokenizer` only opens a path,
//!   so a successful conversion returns [`OpenError::SlowConversionUnavailable`].
//! * **Qwen4 Ultra release bundle** — [`qwen4_release_assets`] is loaded and
//!   its refusals match upstream, but its `tokenizer.json` bytes cannot be
//!   parsed by `tensorfold_core::Tokenizer` (no from-bytes entry point);
//!   [`open_text_tokenizer`] therefore returns an explicit `Load` error when
//!   the bundle loads.
//!
//! Upstream's `hf_text_files.zig` declares no `writeJsonAtomic` or
//! `writeChatTemplate`; `readTemplates` lives in `hf_text.zig:175`.

use serde_json::{Map, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use tensorfold_core::tokenizer::TokenizerError;
use tensorfold_core::tokenizer_qwen2_slow;
use tensorfold_core::Tokenizer;

use crate::qwen4_release_assets;

/// `readJson`'s read limit: 64 MiB (hf_text_files.zig:9).
pub const READ_LIMIT: usize = 64 << 20;

/// The `config.json` EOS document's limit (hf_text.zig:93).
pub const EOS_CONFIG_LIMIT: usize = 64 << 20;

/// The `generation_config.json` EOS document's limit (hf_text.zig:97).
pub const EOS_GENERATION_LIMIT: usize = 1 << 20;

/// The template file's limit (hf_text.zig:130, :177).
pub const TEMPLATE_LIMIT: usize = 16 << 20;

/// A limited read's failure; names follow Zig's error names for messages.
#[derive(Debug)]
pub enum ReadError {
    StreamTooLong,
    Io(std::io::Error),
}

/// Zig's `@errorName` for the common OS read failures.
fn io_name(error: &std::io::Error) -> &'static str {
    use std::io::ErrorKind;
    match error.kind() {
        ErrorKind::NotFound => "FileNotFound",
        ErrorKind::PermissionDenied => "AccessDenied",
        ErrorKind::AlreadyExists => "PathAlreadyExists",
        _ => "Io",
    }
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::StreamTooLong => f.write_str("StreamTooLong"),
            ReadError::Io(error) => f.write_str(io_name(error)),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<std::io::Error> for ReadError {
    fn from(error: std::io::Error) -> Self {
        ReadError::Io(error)
    }
}

/// Reads a file up to `limit` bytes; a larger file is `StreamTooLong`.
///
/// # Errors
/// The file's IO error, or [`ReadError::StreamTooLong`] past `limit`.
pub fn read_limited(path: &Path, limit: usize) -> Result<Vec<u8>, ReadError> {
    let file = std::fs::File::open(path)?;
    if let Ok(meta) = file.metadata() {
        if meta.len() > limit as u64 {
            return Err(ReadError::StreamTooLong);
        }
    }
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(ReadError::StreamTooLong);
    }
    Ok(bytes)
}

/// Reads `dir/name` as JSON, or `null` when missing, too large or malformed.
///
/// Upstream: `hf_text_files.zig:7  pub fn readJson`.
#[must_use]
pub fn read_json(dir: &Path, name: &str) -> Value {
    let path = dir.join(name);
    let Ok(bytes) = read_limited(&path, READ_LIMIT) else {
        return Value::Null;
    };
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

/// The EOS document read's failure; `FileNotFound` is `Ok(null)` instead.
#[derive(Debug)]
pub enum EosReadError {
    BadEos,
    StreamTooLong,
    Io(std::io::Error),
}

impl std::fmt::Display for EosReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EosReadError::BadEos => f.write_str("BadEos"),
            EosReadError::StreamTooLong => f.write_str("StreamTooLong"),
            EosReadError::Io(error) => f.write_str(io_name(error)),
        }
    }
}

impl std::error::Error for EosReadError {}

/// Optional EOS documents are absent only on FileNotFound; malformed present
/// data refuses the text load.
///
/// Upstream: `hf_text_files.zig:14  pub fn readEosJson`.
///
/// # Errors
/// [`EosReadError::BadEos`] for malformed or non-object JSON,
/// [`EosReadError::StreamTooLong`] past `limit`, or another IO error.
pub fn read_eos_json(dir: &Path, name: &str, limit: usize) -> Result<Value, EosReadError> {
    let path = dir.join(name);
    let bytes = match read_limited(&path, limit) {
        Ok(bytes) => bytes,
        Err(ReadError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Value::Null);
        }
        Err(ReadError::StreamTooLong) => return Err(EosReadError::StreamTooLong),
        Err(ReadError::Io(error)) => return Err(EosReadError::Io(error)),
    };
    let doc: Value = serde_json::from_slice(&bytes).map_err(|_| EosReadError::BadEos)?;
    if !doc.is_object() {
        return Err(EosReadError::BadEos);
    }
    Ok(doc)
}

/// What `openTokenizer` can refuse.
#[derive(Debug)]
pub enum OpenError {
    FileNotFound,
    UnsupportedModel,
    InvalidTokenizer,
    MissingMergeToken,
    InvalidAddedTokenId,
    /// qwen2_slow converted the files, but the port has no from-bytes parse.
    SlowConversionUnavailable,
    Tokenizer(TokenizerError),
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::FileNotFound => f.write_str("FileNotFound"),
            OpenError::UnsupportedModel => f.write_str("UnsupportedModel"),
            OpenError::InvalidTokenizer => f.write_str("InvalidTokenizer"),
            OpenError::MissingMergeToken => f.write_str("MissingMergeToken"),
            OpenError::InvalidAddedTokenId => f.write_str("InvalidAddedTokenId"),
            OpenError::SlowConversionUnavailable => f.write_str("SlowConversionUnavailable"),
            OpenError::Tokenizer(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for OpenError {}

fn from_slow(error: tokenizer_qwen2_slow::Error) -> OpenError {
    match error {
        tokenizer_qwen2_slow::Error::InvalidTokenizer => OpenError::InvalidTokenizer,
        tokenizer_qwen2_slow::Error::UnsupportedModel => OpenError::UnsupportedModel,
        tokenizer_qwen2_slow::Error::MissingMergeToken => OpenError::MissingMergeToken,
        tokenizer_qwen2_slow::Error::InvalidAddedTokenId => OpenError::InvalidAddedTokenId,
        tokenizer_qwen2_slow::Error::Io(error)
            if error.kind() == std::io::ErrorKind::NotFound =>
        {
            OpenError::FileNotFound
        }
        tokenizer_qwen2_slow::Error::Io(error) => OpenError::Tokenizer(TokenizerError::Parse(error.to_string())),
    }
}

/// Loads one path the way `tokenizer.loadTokenizer` does: tokenizer.json at
/// `path`, else a Qwen2 slow export converted.
fn load_at_path(path: &Path) -> Result<Tokenizer, OpenError> {
    match Tokenizer::open(path) {
        Ok(tok) => Ok(tok),
        Err(TokenizerError::Open(_)) => {
            if path
                .extension()
                .is_some_and(|extension| extension == "json")
            {
                return Err(OpenError::FileNotFound);
            }
            match tokenizer_qwen2_slow::converted(path) {
                Ok(_converted) => Err(OpenError::SlowConversionUnavailable),
                Err(error) => Err(from_slow(error)),
            }
        }
        Err(error @ TokenizerError::Parse(_)) => Err(OpenError::Tokenizer(error)),
    }
}

/// The checkpoint's tokenizer.json, else the tokenizer/ folder a pipeline
/// keeps it in; `path` names what was read.
///
/// Upstream: `hf_text_files.zig:26  pub fn openTokenizer`.
///
/// # Errors
/// [`OpenError::FileNotFound`] or [`OpenError::UnsupportedModel`] from the
/// loader, or the tokenizer/slow conversion error.
pub fn open_tokenizer(dir: &Path, path: &mut PathBuf) -> Result<Tokenizer, OpenError> {
    *path = dir.to_path_buf();
    let root = match load_at_path(dir) {
        Ok(tok) => return Ok(tok),
        Err(error) => error,
    };
    if !matches!(root, OpenError::FileNotFound | OpenError::UnsupportedModel) {
        return Err(root);
    }
    let sub = dir.join("tokenizer");
    match load_at_path(&sub) {
        Ok(tok) => {
            *path = sub;
            Ok(tok)
        }
        Err(fallback) => {
            // with no tokenizer/ either, the root's own refusal is the answer
            if matches!(root, OpenError::UnsupportedModel)
                && matches!(fallback, OpenError::FileNotFound)
            {
                return Err(root);
            }
            *path = sub;
            Err(fallback)
        }
    }
}

/// An opened text tokenizer and the release bundle it came from, when it did.
#[derive(Debug)]
pub struct Opened {
    pub tok: Tokenizer,
    /// Always `None` in the port: the release bundle's JSON cannot be parsed
    /// into `tensorfold_core::Tokenizer` (documented gap).
    pub release: Option<qwen4_release_assets::Bundle>,
    /// The directory (or .json path) the tokenizer was read from. Port-added
    /// so `hf_text` can compute the dense token count from its tokenizer.json.
    pub path: PathBuf,
}

/// `openTextTokenizer`'s refusal; the message is in `problem`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenTextError {
    Load,
}

/// Select the pinned release bundle only for a Qwen4 model whose ordinary
/// tokenizer files are absent.
///
/// Upstream: `hf_text_files.zig:48  pub fn openTextTokenizer`.
///
/// # Errors
/// [`OpenTextError::Load`], with the reason in `problem`: the tokenizer could
/// not be read, the Qwen4 release bundle refused, or (port gap) the release
/// bundle loaded but its JSON cannot be parsed into the port's tokenizer.
pub fn open_text_tokenizer(
    lookup_dir: &Path,
    model_dir: &Path,
    probe: &Value,
    problem: &mut String,
) -> Result<Opened, OpenTextError> {
    let mut path = model_dir.to_path_buf();
    match open_tokenizer(lookup_dir, &mut path) {
        Ok(tok) => Ok(Opened {
            tok,
            release: None,
            path,
        }),
        Err(error) => {
            if matches!(
                error,
                OpenError::FileNotFound | OpenError::UnsupportedModel
            ) && qwen4_release_assets::family(probe)
            {
                let mut why = qwen4_release_assets::Why::default();
                match qwen4_release_assets::load(model_dir, &mut why) {
                    Err(err) => {
                        *problem = qwen4_release_assets::refusal(&err, &why);
                        return Err(OpenTextError::Load);
                    }
                    Ok(Some(_bundle)) => {
                        // Documented gap: the bundle's tokenizer.json bytes
                        // cannot be handed to tensorfold_core::Tokenizer.
                        *problem = "cannot parse the pinned Qwen4 Ultra release tokenizer.json (Qwen4ReleaseTokenizerUnsupported)".into();
                        return Err(OpenTextError::Load);
                    }
                    Ok(None) => {}
                }
            }
            *problem = format!("cannot read {}/tokenizer.json ({error})", path.display());
            Err(OpenTextError::Load)
        }
    }
}

/// Every ``*_token`` string (or ``{"content": ...}``) in tokenizer_config.json,
/// as apply_chat_template passes them.
///
/// Upstream: `hf_text_files.zig:66  pub fn specialsOf`.
#[must_use]
pub fn specials_of(config: &Value) -> Value {
    let mut out = Map::new();
    if let Value::Object(object) = config {
        for (key, value) in object {
            if !key.ends_with("_token") {
                continue;
            }
            match value {
                Value::String(_) => {
                    out.insert(key.clone(), value.clone());
                }
                Value::Object(inner) => {
                    if let Some(content @ Value::String(_)) = inner.get("content") {
                        out.insert(key.clone(), content.clone());
                    }
                }
                _ => {}
            }
        }
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The least tokenizer.json `loadTokenizer` accepts: a BPE model with a
    /// vocabulary and no merges (hf_text_files.zig:83).
    const MINI: &str = r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;

    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new() -> TmpDir {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-hf-text-files-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TmpDir(path)
        }

        fn real_path(&self) -> PathBuf {
            std::fs::canonicalize(&self.0).unwrap_or_else(|_| self.0.clone())
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Mirrors `hf_text_files.zig:87`: the root's own file is read and `path`
    /// stays the checkpoint folder.
    #[test]
    fn tokenizer_json_the_root_s_file_is_read_and_path_stays_the_checkpoint_folder() {
        let tmp = TmpDir::new();
        std::fs::write(tmp.0.join("tokenizer.json"), MINI).unwrap();
        let dir = tmp.real_path();
        let mut path = PathBuf::new();
        let tok = open_tokenizer(&dir, &mut path).expect("root tokenizer");
        assert_eq!(path, dir);
        assert!(tok.vocab_size() > 0);
    }

    /// Mirrors `hf_text_files.zig:103`: a folder holding only tokenizer/ is
    /// opened there and `path` names that join.
    #[test]
    fn tokenizer_json_a_folder_holding_only_tokenizer_is_opened_there_and_path_names_that_join() {
        let tmp = TmpDir::new();
        std::fs::create_dir_all(tmp.0.join("tokenizer")).unwrap();
        std::fs::write(tmp.0.join("tokenizer/tokenizer.json"), MINI).unwrap();
        let dir = tmp.real_path();
        let mut path = PathBuf::new();
        let tok = open_tokenizer(&dir, &mut path).expect("nested tokenizer");
        assert_eq!(path, dir.join("tokenizer"));
        assert!(tok.vocab_size() > 0);
    }

    /// Mirrors `hf_text_files.zig:119`: a root config naming a slow class we do
    /// not convert still opens tokenizer/ (Qwen4Tokenizer → UnsupportedModel).
    #[test]
    fn tokenizer_json_a_root_config_naming_a_slow_class_we_do_not_convert_still_opens_tokenizer() {
        let tmp = TmpDir::new();
        std::fs::write(
            tmp.0.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"Qwen4Tokenizer"}"#,
        )
        .unwrap();
        let dir = tmp.real_path();
        let mut path = PathBuf::new();
        // no tokenizer/ yet: the root's UnsupportedModel stands and `path` names the root
        let err = open_tokenizer(&dir, &mut path).unwrap_err();
        assert!(matches!(err, OpenError::UnsupportedModel), "{err:?}");
        assert_eq!(path, dir);
        std::fs::create_dir_all(tmp.0.join("tokenizer")).unwrap();
        std::fs::write(tmp.0.join("tokenizer/tokenizer.json"), MINI).unwrap();
        let _tok = open_tokenizer(&dir, &mut path).expect("nested tokenizer");
        assert_eq!(path, dir.join("tokenizer"));
    }

    /// Mirrors `hf_text_files.zig:139`: neither place has it, so the loader's
    /// own error (FileNotFound) is the answer and `path` names the nested join.
    #[test]
    fn tokenizer_json_neither_place_has_it_so_the_loader_s_own_error_is_the_answer() {
        let tmp = TmpDir::new();
        let dir = tmp.real_path();
        let mut path = PathBuf::new();
        let err = open_tokenizer(&dir, &mut path).unwrap_err();
        assert!(matches!(err, OpenError::FileNotFound), "{err:?}");
        assert_eq!(path, dir.join("tokenizer"));
    }
}
