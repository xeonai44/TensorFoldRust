//! Where a ZONOS3 Mini release (a snapshot of its Hugging Face repo) keeps
//! its parts, read from its own registries.
//!
//! Port of `zig/src/families/zonos3/release.zig` (119 lines).

use crate::config::{CODEBOOK_SIZE, CODEBOOKS};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

pub const LM_DIR: &str = "lm/zonos3_mini";
/// The SuperBPE tokenizer params.json names, inside the language model's folder.
pub const TOKENIZER_FILE: &str = "tokenizer/superbpe8192.json";
/// The codec encoder's SSL teacher, a folder with its model.safetensors.
pub const TEACHER_DIR: &str = "autoencoder/teacher";
/// The reference servers' default decoder: the pruned multi-resolution iSTFT
/// head.
pub const DEFAULT_DECODER: &str = "keep2_plain";
/// A decoder's registry: codec_registry.json, or codec_registry_<id>.json.
const REGISTRIES: [&str; 2] = [
    "registries/codec_registry.json",
    "registries/codec_registry_{s}.json",
];

/// Where one release's parts are.
///
/// Upstream: `release.zig:15  pub const Release`.
#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub root: PathBuf,
    /// params.json, model.pth and the tokenizer.
    pub lm: PathBuf,
    pub tokenizer: PathBuf,
    pub generator: PathBuf,
    /// The chosen decoder's checkpoint.
    pub head: PathBuf,
    pub decoder: String,
    /// The codec's frame of digital silence.
    pub silence: [i32; CODEBOOKS],
    pub headroom_db: f32,
}

/// The registry reader's refusals (upstream's error set plus the JSON and IO).
#[derive(Debug)]
pub enum Error {
    BadRegistry,
    BadConfig,
    NoSuchDecoder,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadRegistry => "BadRegistry",
            Error::BadConfig => "BadConfig",
            Error::NoSuchDecoder => "NoSuchDecoder",
            Error::Json(e) => return e.fmt(f),
            Error::Io(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// A registry's path inside the release: relative, never out of the folder.
///
/// Upstream: `release.zig:32  fn inside`.
fn inside(path: &str) -> Result<&str, Error> {
    if path.is_empty() || path.starts_with('/') || path.contains("..") || path.contains("://") {
        return Err(Error::BadRegistry);
    }
    Ok(path)
}

fn string<'a>(o: &'a Map<String, Value>, name: &str) -> Result<&'a str, Error> {
    match o.get(name) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(Error::BadRegistry),
    }
}

fn read_json(path: &Path) -> Result<Map<String, Value>, Error> {
    let text = std::fs::read(path)?;
    let doc: Value = serde_json::from_slice(&text)?;
    match doc {
        Value::Object(o) => Ok(o),
        _ => Err(Error::BadRegistry),
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    match v {
        Value::Object(o) => Ok(o),
        _ => Err(Error::BadRegistry),
    }
}

/// Whether `root` is a ZONOS3 Mini release: it has no config.json, its model's
/// params.json sits under lm/.
///
/// Upstream: `release.zig:49  pub fn present`.
pub fn present(root: &Path) -> bool {
    root.join(LM_DIR).join("params.json").exists()
}

/// Where `root`'s tokenizer loads from: a release keeps it beside its
/// language model, any other checkpoint at its root.
///
/// Upstream: `release.zig:57  pub fn tokenizerAt`.
pub fn tokenizer_at(root: &Path) -> PathBuf {
    if present(root) {
        root.join(LM_DIR).join(TOKENIZER_FILE)
    } else {
        root.to_path_buf()
    }
}

/// `decoder`: a decoder id (the folder of its head under autoencoder/heads),
/// or None for the default.
///
/// Upstream: `release.zig:62  pub fn open`.
///
/// # Errors
/// [`Error::NoSuchDecoder`] for an unknown or malformed id,
/// [`Error::BadConfig`] for a params.json without the model, and
/// [`Error::BadRegistry`] for a malformed registry, silence frame or path.
pub fn open(root: &Path, decoder: Option<&str>) -> Result<Release, Error> {
    let id = decoder.unwrap_or(DEFAULT_DECODER);
    if !id
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
    {
        return Err(Error::NoSuchDecoder);
    }
    let lm = root.join(LM_DIR);
    let params = read_json(&lm.join("params.json"))?;
    let model = params.get("model").ok_or(Error::BadConfig)?;
    let model = object(model).map_err(|_| Error::BadConfig)?;
    let codec = string(model, "audio_codec")?;
    let spec = model.get("text_tokenizer_spec").ok_or(Error::BadConfig)?;
    let spec = object(spec).map_err(|_| Error::BadConfig)?;
    let tokenizer = lm.join(inside(string(spec, "path")?)?);

    let mut r = Release {
        root: root.to_path_buf(),
        lm,
        tokenizer,
        generator: PathBuf::new(),
        head: PathBuf::new(),
        decoder: id.to_string(),
        silence: [0; CODEBOOKS],
        headroom_db: 0.0,
    };
    let mut found = false;
    for pattern in REGISTRIES {
        let name = if pattern.contains("{s}") {
            pattern.replace("{s}", id)
        } else {
            pattern.to_string()
        };
        let doc = match read_json(&root.join(name)) {
            Ok(doc) => doc,
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in doc.values() {
            let Ok(entry) = object(entry) else { continue };
            if string(entry, "codec").unwrap_or("") != codec {
                continue;
            }
            let Some(Value::Object(d)) = entry.get("decoder") else {
                continue;
            };
            let campaign = inside(string(d, "campaign")?)?;
            let campaign_name = Path::new(campaign)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if campaign_name != id {
                continue;
            }
            r.generator = root.join(inside(string(entry, "checkpoint")?)?);
            r.head = root.join(campaign).join(inside(string(d, "checkpoint")?)?);
            if let Some(h) = d.get("headroom_db") {
                r.headroom_db = match h {
                    Value::Number(n) => {
                        if let Some(i) = n.as_i64() {
                            i as f32
                        } else if let Some(u) = n.as_u64() {
                            u as f32
                        } else {
                            n.as_f64().unwrap_or(0.0) as f32
                        }
                    }
                    _ => return Err(Error::BadRegistry),
                };
            }
            found = true;
        }
    }
    if !found {
        return Err(Error::NoSuchDecoder);
    }
    let silence =
        read_json(&root.join(format!("registries/silence_frame_{}.json", inside(codec)?)))?;
    let frame = match silence.get("frame") {
        Some(Value::Array(items)) if items.len() == CODEBOOKS => items,
        _ => return Err(Error::BadRegistry),
    };
    for (code, v) in r.silence.iter_mut().zip(frame) {
        match v {
            Value::Number(n) => {
                let Some(i) = n.as_i64() else {
                    return Err(Error::BadRegistry);
                };
                if !(0..CODEBOOK_SIZE as i64).contains(&i) {
                    return Err(Error::BadRegistry);
                }
                *code = i as i32;
            }
            _ => return Err(Error::BadRegistry),
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors release.zig:112: a path in the release, never out of the folder.
    #[test]
    fn inside_stays_in_the_release() {
        assert_eq!(
            inside("autoencoder/generator.pt").expect("a relative path"),
            "autoencoder/generator.pt"
        );
        for bad in ["autoencoder/../../x", "/abs/path", "hf://owner/repo/x", ""] {
            assert!(
                matches!(inside(bad), Err(Error::BadRegistry)),
                "path {bad:?}"
            );
        }
    }
}
