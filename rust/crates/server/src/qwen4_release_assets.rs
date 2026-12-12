//! Signed release text assets for the exact published Qwen4 Ultra snapshot
//! with only tiktoken ranks.
//!
//! Port of `zig/src/server/qwen4_release_assets.zig` (115 lines).

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The SHA-256 each file must have: the published Ultra snapshot's; the asset
/// tests inject their own.
///
/// Upstream: `qwen4_release_assets.zig:7  pub const Pins`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pins {
    pub config: &'static str,
    pub tokenizer_config: &'static str,
    pub ranks: &'static str,
    pub tokenizer: &'static str,
    pub template: &'static str,
}

impl Default for Pins {
    fn default() -> Self {
        Pins {
            config: "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
            tokenizer_config: "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
            ranks: "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
            tokenizer: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
            template: "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
        }
    }
}

/// The file a load stopped at and the SHA-256 it must have; empty when no
/// pinned file was being read.
///
/// Upstream: `qwen4_release_assets.zig:16  pub const Why`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    pub path: String,
    pub pin: String,
}

/// The loaded tokenizer and template text.
///
/// Upstream: `qwen4_release_assets.zig:18  pub const Bundle`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub json: Vec<u8>,
    pub jinja: Vec<u8>,
}

/// The asset loader's refusals (upstream's error set plus the IO and JSON).
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// A read past its file limit.
    StreamTooLong,
    Qwen4TokenizerDigest,
    MissingReleaseLocation,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => e.fmt(f),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::Qwen4TokenizerDigest => f.write_str("Qwen4TokenizerDigest"),
            Error::MissingReleaseLocation => f.write_str("MissingReleaseLocation"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// Whether the probe is the Qwen4 MoE family.
///
/// Upstream: `qwen4_release_assets.zig:23  pub fn family`.
pub fn family(probe: &Value) -> bool {
    match probe {
        Value::Object(o) => {
            matches!(o.get("model_type"), Some(Value::String(s)) if s == "qwen4_moe")
        }
        _ => false,
    }
}

/// The files one release reads.
struct Paths {
    tokenizer_config: PathBuf,
    ranks: PathBuf,
    json: PathBuf,
    jinja: PathBuf,
}

fn present(path: &Path) -> Result<bool, Error> {
    match std::fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(e)),
    }
}

fn matches(bytes: &[u8], hex: &str) -> bool {
    let digest = Sha256::digest(bytes);
    let text: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    text == hex
}

fn read_limited(path: &Path, limit: usize) -> Result<Vec<u8>, Error> {
    let bytes = std::fs::read(path)?;
    if bytes.len() > limit {
        return Err(Error::StreamTooLong);
    }
    Ok(bytes)
}

fn checked(path: &Path, expected: &str, limit: usize, why: &mut Why) -> Result<Vec<u8>, Error> {
    why.path = path.to_string_lossy().into_owned();
    why.pin = expected.to_string();
    let bytes = read_limited(path, limit)?;
    if !matches(&bytes, expected) {
        return Err(Error::Qwen4TokenizerDigest);
    }
    *why = Why::default();
    Ok(bytes)
}

/// Paths for the pinned config with no ordinary tokenizer; a tokenizer-compat/
/// copy stands for a bundled file.
fn paths(model_dir: &Path, exe: Option<&Path>, config_pin: &str) -> Result<Option<Paths>, Error> {
    let config = model_dir.join("config.json");
    let raw_config = match read_limited(&config, 64 << 10) {
        Ok(bytes) => bytes,
        Err(Error::StreamTooLong) => return Ok(None),
        Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !matches(&raw_config, config_pin) {
        return Ok(None);
    }
    for candidate in ["tokenizer.json", "tokenizer/tokenizer.json"] {
        if present(&model_dir.join(candidate))? {
            return Ok(None);
        }
    }
    let executable = match exe {
        Some(e) => e.to_path_buf(),
        None => std::env::current_exe()?,
    };
    let bin = executable.parent().ok_or(Error::MissingReleaseLocation)?;
    let root = bin.parent().ok_or(Error::MissingReleaseLocation)?;
    let own_json = model_dir.join("tokenizer-compat").join("tokenizer.json");
    let own_jinja = model_dir
        .join("tokenizer-compat")
        .join("chat_template.jinja");
    let bundled = root
        .join("share")
        .join("tensorfold")
        .join("tokenizers")
        .join("qwen4-ultra");
    Ok(Some(Paths {
        tokenizer_config: model_dir.join("tokenizer_config.json"),
        ranks: model_dir.join("tiktoken.model"),
        json: if present(&own_json)? {
            own_json
        } else {
            bundled.join("tokenizer.json")
        },
        jinja: if present(&own_jinja)? {
            own_jinja
        } else {
            bundled.join("chat_template.jinja")
        },
    }))
}

/// The loaded assets, or None when the model is not this pinned release.
///
/// Upstream: `qwen4_release_assets.zig:88  pub fn loadAt`.
///
/// # Errors
/// The IO's, [`Error::Qwen4TokenizerDigest`] for a file off its pin, and
/// [`Error::MissingReleaseLocation`] without an install root.
pub fn load_at(
    model_dir: &Path,
    exe: Option<&Path>,
    pins: &Pins,
    why: &mut Why,
) -> Result<Option<Bundle>, Error> {
    let Some(p) = paths(model_dir, exe, pins.config)? else {
        return Ok(None);
    };
    let _ = checked(&p.tokenizer_config, pins.tokenizer_config, 64 << 10, why)?;
    let _ = checked(&p.ranks, pins.ranks, 8 << 20, why)?;
    Ok(Some(Bundle {
        json: checked(&p.json, pins.tokenizer, 24 << 20, why)?,
        jinja: checked(&p.jinja, pins.template, 64 << 10, why)?,
    }))
}

/// [`load_at`] with the published pins and the running executable.
///
/// Upstream: `qwen4_release_assets.zig:101  pub fn load`.
///
/// # Errors
/// The same as [`load_at`].
pub fn load(model_dir: &Path, why: &mut Why) -> Result<Option<Bundle>, Error> {
    load_at(model_dir, None, &Pins::default(), why)
}

/// The startup refusal: the error, and the file being read with the SHA-256 it
/// must have.
///
/// Upstream: `qwen4_release_assets.zig:105  pub fn refusal`.
pub fn refusal(err: &Error, why: &Why) -> String {
    let head = "cannot load pinned Qwen4 Ultra release tokenizer assets";
    if why.path.is_empty() {
        return format!("{head} ({err})");
    }
    format!("{head} ({err}): {} must have SHA-256 {}", why.path, why.pin)
}

/// The files a witness dump writes.
///
/// Upstream: `qwen4_release_assets.zig:111  pub const WitnessFiles`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessFiles {
    pub labels: [&'static str; 3],
    pub paths: [PathBuf; 3],
}

/// The witness files for the pinned release, or None.
///
/// Upstream: `qwen4_release_assets.zig:117  pub fn witnessFiles`.
///
/// # Errors
/// The same as [`load_at`].
pub fn witness_files(model_dir: &Path) -> Result<Option<WitnessFiles>, Error> {
    let Some(p) = paths(model_dir, None, Pins::default().config)? else {
        return Ok(None);
    };
    Ok(Some(WitnessFiles {
        labels: [
            "tiktoken.model",
            "release-qwen4-tokenizer.json",
            "release-qwen4-chat-template.jinja",
        ],
        paths: [p.ranks, p.json, p.jinja],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen4-assets-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// Upstream has no walk for the family probe or the digest; this one pins
    /// both, plus the refusal text.
    #[test]
    fn the_family_and_digest_are_exact() {
        assert!(family(&json!({ "model_type": "qwen4_moe" })));
        assert!(!family(&json!({ "model_type": "qwen4_exp" })));
        assert!(!family(&json!(3)));
        // the known SHA-256 of "abc"
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(matches(b"abc", abc));
        assert!(!matches(b"abd", abc));
        let err = Error::Qwen4TokenizerDigest;
        assert_eq!(
            refusal(&err, &Why::default()),
            "cannot load pinned Qwen4 Ultra release tokenizer assets (Qwen4TokenizerDigest)"
        );
        let why = Why {
            path: "config.json".into(),
            pin: "ab".into(),
        };
        assert!(refusal(&err, &why).contains("config.json must have SHA-256 ab"));
    }

    /// Upstream has no walk for the loader; this one builds a pinned release
    /// folder, loads it, and pins the wrong-pin and missing-config paths.
    #[test]
    fn the_pinned_release_loads_and_off_pins_refuse() {
        let dir = temp("load");
        let files = [
            ("config.json", b"{}".as_slice()),
            ("tokenizer_config.json", b"tc".as_slice()),
            ("tiktoken.model", b"ranks".as_slice()),
            ("tokenizer-compat/tokenizer.json", b"tokenizer".as_slice()),
            ("tokenizer-compat/chat_template.jinja", b"jinja".as_slice()),
        ];
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("folder");
            std::fs::write(&path, bytes).expect("file");
        }
        let pins = Pins {
            config: Box::leak(hex(b"{}").into_boxed_str()),
            tokenizer_config: Box::leak(hex(b"tc").into_boxed_str()),
            ranks: Box::leak(hex(b"ranks").into_boxed_str()),
            tokenizer: Box::leak(hex(b"tokenizer").into_boxed_str()),
            template: Box::leak(hex(b"jinja").into_boxed_str()),
        };
        let mut why = Why::default();
        let bundle = load_at(&dir, Some(&dir.join("bin/tensorfold")), &pins, &mut why)
            .expect("the pinned release")
            .expect("a bundle");
        assert_eq!(bundle.json, b"tokenizer");
        assert_eq!(bundle.jinja, b"jinja");
        assert_eq!(why, Why::default());

        let mut off = pins;
        off.ranks = "00";
        let mut why = Why::default();
        assert!(matches!(
            load_at(&dir, Some(&dir.join("bin/tensorfold")), &off, &mut why),
            Err(Error::Qwen4TokenizerDigest)
        ));
        assert!(why.path.ends_with("tiktoken.model"));
        assert_eq!(why.pin, "00");

        let empty = temp("empty");
        let mut why = Why::default();
        assert!(
            load_at(&empty, Some(&dir), &pins, &mut why)
                .expect("no release")
                .is_none()
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
        std::fs::remove_dir_all(&empty).expect("cleanup");
    }
}
