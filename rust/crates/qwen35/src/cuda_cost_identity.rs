//! Checkpoint structure and descriptor stamps identify the drafter without
//! hashing its weight payload again.
//!
//! Port of `zig/src/families/qwen3_5/cuda_cost_identity.zig` (82 lines) and
//! its inline walk at `:58`. The structural identity is the ported
//! `tensorfold_core::checkpoint_identity::identity`; descriptor stamps come
//! from `tensorfold_core::digest_key::Key`.
//!
//! Live EXLR8 folders are opened through the ported `tensorfold_qwen_shared`
//! `Reader` (`exlr8_reader.zig:10`), whose digest is returned; a folder with no
//! EXLR8 manifest follows the structural/descriptor identity path.

use std::io::Read;
use std::path::Path;

use tensorfold_core::checkpoint_identity;
use tensorfold_core::digest_key::{self, Key};
use tensorfold_core::sha2::{Digest, Sha256};
use tensorfold_qwen_shared::plan::Problem;
use tensorfold_qwen_shared::reader::{Error as Exlr8Error, Reader as Exlr8Reader};

const LIMIT: u64 = 1 << 26;

/// Why a checkpoint identity was refused.
#[derive(Debug)]
pub enum Error {
    /// An EXLR8 release was detected with no selected manifest.
    QwenExlr8Profile,
    /// The live EXLR8 reader refused the release (manifest, plan, matrix or
    /// hash sidecar).
    Exlr8(Exlr8Error),
    BadIndex,
    StreamTooLong,
    Identity(checkpoint_identity::Error),
    Io(std::io::Error),
    Json(serde_json::Error),
    Stat(digest_key::DigestStatError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::QwenExlr8Profile => f.write_str("QwenExlr8Profile"),
            Error::Exlr8(e) => write!(f, "{e}"),
            Error::BadIndex => f.write_str("BadIndex"),
            Error::StreamTooLong => f.write_str("StreamTooLong"),
            Error::Identity(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "{e}"),
            Error::Json(e) => write!(f, "{e}"),
            Error::Stat(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<checkpoint_identity::Error> for Error {
    fn from(e: checkpoint_identity::Error) -> Error {
        Error::Identity(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::Json(e)
    }
}

impl From<digest_key::DigestStatError> for Error {
    fn from(e: digest_key::DigestStatError) -> Error {
        Error::Stat(e)
    }
}

fn from_reader(e: Exlr8Error) -> Error {
    match e {
        Exlr8Error::QwenExlr8Profile => Error::QwenExlr8Profile,
        other => Error::Exlr8(other),
    }
}

fn read_bounded(path: &Path) -> Result<Vec<u8>, Error> {
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err(Error::StreamTooLong);
    }
    Ok(bytes)
}

/// The drafter's checkpoint identity digest.
///
/// Upstream: `cuda_cost_identity.zig:5  pub fn checkpoint`.
///
/// # Errors
/// [`Error`] for an EXLR8 reader refusal, a bad index, an unreadable file or an
/// identity refusal.
pub fn checkpoint(dir: &Path) -> Result<[u8; 32], Error> {
    checkpoint_variant(dir, None)
}

/// `checkpoint` of an EXLR8 folder served with `--variant`: the chosen
/// manifest's files and name.
///
/// Upstream: `cuda_cost_identity.zig:10  pub fn checkpointVariant`.
///
/// # Errors
/// [`Error`] for an EXLR8 reader refusal, a bad index, an unreadable file or an
/// identity refusal.
pub fn checkpoint_variant(dir: &Path, variant: Option<&str>) -> Result<[u8; 32], Error> {
    if Exlr8Reader::probe(dir).map_err(from_reader)? {
        let mut why = Problem::default();
        let reader = Exlr8Reader::open(dir, variant, &mut why).map_err(from_reader)?;
        let Some(reader) = reader else {
            return Err(Error::QwenExlr8Profile);
        };
        return Ok(reader.digest());
    }
    let mut hash = Sha256::new();
    let structural = checkpoint_identity::identity(dir)?;
    hash.update(structural);
    hash.update(dir.as_os_str().as_encoded_bytes());
    let mut names: Vec<String> = Vec::new();
    let index = dir.join("model.safetensors.index.json");
    match read_bounded(&index) {
        Ok(bytes) => {
            let value: serde_json::Value = serde_json::from_slice(&bytes)?;
            let Some(map) = value
                .as_object()
                .and_then(|o| o.get("weight_map"))
                .and_then(serde_json::Value::as_object)
            else {
                return Err(Error::BadIndex);
            };
            for item in map.values() {
                let Some(name) = item.as_str() else {
                    return Err(Error::BadIndex);
                };
                names.push(name.to_owned());
            }
        }
        Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
            names.push("model.safetensors".to_owned());
        }
        Err(e) => return Err(e),
    }
    names.sort_unstable();
    let mut previous: Option<&str> = None;
    for name in &names {
        if previous == Some(name.as_str()) {
            continue;
        }
        previous = Some(name.as_str());
        let file = std::fs::File::open(dir.join(name))?;
        let stamp: Key = Key::of(&file)?;
        hash.update(name.as_bytes());
        hash.update(
            format!(
                "\n{}/{}/{}/{}/{}\n",
                stamp.device, stamp.inode, stamp.size, stamp.mtime, stamp.ctime
            )
            .as_bytes(),
        );
    }
    let out: [u8; 32] = hash.finalize().into();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            let id = NEXT.fetch_add(1, Ordering::SeqCst);
            let root = std::env::temp_dir().join(format!(
                "tf-qwen35-cost-identity-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("temp dir");
            TempDir(root)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Mirrors `cuda_cost_identity.zig:58  test "cost identity: stable reads
    /// reuse a drafter, while a changed payload at the same path invalidates
    /// it"`.
    #[test]
    fn cost_identity_stable_reads_reuse_a_drafter_while_a_changed_payload_invalidates_it() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        std::fs::write(root.join("config.json"), b"{\"model_type\":\"test\"}").unwrap();
        let header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
        let mut bytes = vec![0u8; 8 + header.len() + 4];
        bytes[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        bytes[8..8 + header.len()].copy_from_slice(header.as_bytes());
        let model = root.join("model.safetensors");
        std::fs::write(&model, &bytes).unwrap();
        let first = checkpoint(root).unwrap();
        assert_eq!(first, checkpoint(root).unwrap());
        *bytes.last_mut().unwrap() = 1;
        let before = std::fs::metadata(&model).unwrap().modified().unwrap();
        std::fs::write(&model, &bytes).unwrap();
        // Coarse-tick filesystems can give both writes one mtime: stamp the
        // rewrite later to test identity, not the clock.
        let rewritten = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&model)
            .unwrap();
        let times =
            std::fs::FileTimes::new().set_modified(before + std::time::Duration::from_secs(1));
        rewritten.set_times(times).unwrap();
        drop(rewritten);
        let changed = checkpoint(root).unwrap();
        assert_ne!(first, changed);
    }

    /// Port-added: an indexed checkpoint reads its sorted shard names, while a
    /// malformed weight map refuses; an EXLR8 manifest is detected by name.
    #[test]
    fn port_added_index_sorting_bad_index_and_exlr8_probe() {
        let tmp = TempDir::new();
        let root = &tmp.0;
        std::fs::write(root.join("config.json"), b"{\"model_type\":\"test\"}").unwrap();
        let header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
        let mut bytes = vec![0u8; 8 + header.len() + 4];
        bytes[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        bytes[8..8 + header.len()].copy_from_slice(header.as_bytes());
        std::fs::write(root.join("model.safetensors"), &bytes).unwrap();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            "{\"weight_map\":{\"a\":\"model.safetensors\",\"b\":\"model.safetensors\"}}",
        )
        .unwrap();
        let indexed = checkpoint(root).unwrap();
        assert_eq!(indexed, checkpoint_variant(root, Some("bit235")).unwrap());
        std::fs::write(
            root.join("model.safetensors.index.json"),
            "{\"weight_map\":{\"a\":1}}",
        )
        .unwrap();
        assert!(matches!(
            checkpoint(root),
            Err(Error::BadIndex)
                | Err(Error::Identity(
                    tensorfold_core::checkpoint_identity::Error::BadIndex
                ))
        ));
        std::fs::remove_file(root.join("model.safetensors.index.json")).unwrap();
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        // A legacy manifest name is not an EXLR8 release.
        std::fs::write(
            root.join("manifests/exlr8-manifest-home.json"),
            "{\"format\":\"exlr8-manifest\",\"name\":\"home\"}",
        )
        .unwrap();
        checkpoint(root).unwrap();
        std::fs::write(
            root.join("manifests/exlr8-manifest-bit235.json"),
            "{\"format\":\"exlr8-v2-manifest\",\"name\":\"bit235\",\"layers\":{}}",
        )
        .unwrap();
        // The manifest is selected and opened by the live reader; the missing
        // release `dense/` directory is a filesystem refusal, not the unknown
        // profile refusal.
        assert!(matches!(
            checkpoint_variant(root, Some("bit235")),
            Err(Error::Exlr8(Exlr8Error::Io(_)))
        ));
        // A variant with no manifest for the profile is still refused by name.
        assert!(matches!(
            checkpoint_variant(root, Some("k5")),
            Err(Error::QwenExlr8Profile)
        ));
        // An unknown profile name in the manifest is refused by the reader.
        std::fs::write(
            root.join("manifests/exlr8-manifest-bit235.json"),
            "{\"format\":\"exlr8-v4-manifest\",\"name\":\"future\",\"layers\":{},\"dense\":{}}",
        )
        .unwrap();
        std::fs::remove_file(root.join("manifests/exlr8-manifest-bit235.json")).unwrap();
        std::fs::write(
            root.join("manifests/exlr8-manifest-future.json"),
            "{\"format\":\"exlr8-v4-manifest\",\"name\":\"future\",\"layers\":{},\"dense\":{}}",
        )
        .unwrap();
        assert!(matches!(checkpoint(root), Err(Error::QwenExlr8Profile)));
    }
}
