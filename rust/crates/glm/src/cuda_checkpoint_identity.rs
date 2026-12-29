//! GLM TP checkpoint identity, including the sidecars outside the safetensors index.
//!
//! Port of `zig/src/families/glm/cuda_checkpoint_identity.zig` (103 lines):
//! `of` (:7), `sidecarIdentity` (:13), `listSidecars` (:35), `hashSidecar`
//! (:59) and the inline walk (:85), plus the four walks of
//! `cuda_checkpoint_identity_test.zig` (:32, :63, :90, :104). The sidecar
//! listing uses the core `tfq3_format::list_sidecars` helper
//! (`tfq3_format.zig` sidecar listing parity).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tensorfold_core::checkpoint_identity;
use tensorfold_core::digest_cache::{self, Cache, Loader, MAX_ENTRIES, Value};
use tensorfold_core::sha2::{Digest, Sha256};
use tensorfold_core::tfq3_format;

/// Why a TP checkpoint identity refused.
#[derive(Debug)]
pub enum Error {
    Identity(checkpoint_identity::Error),
    Digest(digest_cache::Error),
    Io(std::io::Error),
    ShortTfq3File,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Identity(e) => e.fmt(f),
            Error::Digest(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
            Error::ShortTfq3File => f.write_str("ShortTfq3File"),
        }
    }
}

impl std::error::Error for Error {}

impl From<checkpoint_identity::Error> for Error {
    fn from(e: checkpoint_identity::Error) -> Error {
        Error::Identity(e)
    }
}

impl From<digest_cache::Error> for Error {
    fn from(e: digest_cache::Error) -> Error {
        Error::Digest(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

/// TP1 and non-TFQ keep the original identity; all TFQ formats use the loader's detection result.
///
/// Upstream: `cuda_checkpoint_identity.zig:7  pub fn of`.
///
/// # Errors
/// The checkpoint digest's refusal, a cache/I/O failure, or a short sidecar read.
pub fn of(dir: &Path, world: usize, is_tfq: bool) -> Result<[u8; 32], Error> {
    let base = crate::cuda_ranks::artifact(dir)?;
    if !is_tfq || world == 1 {
        return Ok(base);
    }
    sidecar_identity(dir, base)
}

/// Upstream: `cuda_checkpoint_identity.zig:13  fn sidecarIdentity`.
fn sidecar_identity(dir: &Path, base: [u8; 32]) -> Result<[u8; 32], Error> {
    let root = digest_cache::environment_root()?;
    let cache = Cache {
        root,
        limit: MAX_ENTRIES,
    };
    let mut hash = Sha256::new();
    hash.update(b"GLM-TFQ-TP-v2");
    hash.update(base);
    for name in [
        "pw_v3_tables.bin",
        "pw_v4_e8p_tables.bin",
        "pw_v5_tables.bin",
    ] {
        let path = dir.join(name);
        match std::fs::metadata(&path) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::Io(e)),
        }
        hash_sidecar(&cache, &mut hash, &path)?;
    }
    for path in tfq3_format::list_sidecars(dir)? {
        hash_sidecar(&cache, &mut hash, &path)?;
    }
    Ok(hash.finalize().into())
}

/// Upstream: `cuda_checkpoint_identity.zig:59  fn hashSidecar`.
fn hash_sidecar(cache: &Cache, hash: &mut Sha256, path: &Path) -> Result<(), Error> {
    let mut loader = SidecarHash;
    let item = cache.get(path, false, &mut loader)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let n: u64 = name.len() as u64;
    hash.update(n.to_ne_bytes());
    hash.update(name.as_bytes());
    hash.update(item.value.sha256);
    Ok(())
}

/// The sidecar digest cache's loader: a 256 KiB positional SHA-256 walk.
///
/// Upstream: `cuda_checkpoint_identity.zig:68  const SidecarHash`.
struct SidecarHash;

impl Loader for SidecarHash {
    type Error = Error;

    fn read(&mut self, file: &File, size: u64) -> Result<Value, Self::Error> {
        let mut buffer = [0u8; 256 * 1024];
        let mut hash = Sha256::new();
        let mut pos: u64 = 0;
        while pos < size {
            let count = ((size - pos) as usize).min(buffer.len());
            let mut handle = file;
            handle.seek(SeekFrom::Start(pos)).map_err(Error::Io)?;
            if let Err(e) = handle.read_exact(&mut buffer[..count]) {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    return Err(Error::ShortTfq3File);
                }
                return Err(Error::Io(e));
            }
            hash.update(&buffer[..count]);
            pos += count as u64;
        }
        Ok(Value {
            sha256: hash.finalize().into(),
            shared: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::tfq3_format::{FORMAT_VERSION, MAGIC_LAYER, MAGIC_NONMOE};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-glm-checkpoint-identity-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Upstream: `cuda_checkpoint_identity.zig:85`'s walk.
    #[test]
    fn cuda_tfq3_tp_sidecar_content_and_membership_bind_rank_and_cache_identity_without_a_folder_name_dependency()
     {
        let tmp = TempDir::new("inline");
        let dir = tmp.path();
        fs::write(dir.join("pw_v3_tables.bin"), b"synthetic table identity").unwrap();
        fs::write(dir.join("layer_03.tffpw"), b"synthetic expert identity").unwrap();
        let before = sidecar_identity(dir, [0u8; 32]).unwrap();
        fs::write(dir.join("layer_03.tffpw"), b"SYNTHETIC expert identity").unwrap();
        let after = sidecar_identity(dir, [0u8; 32]).unwrap();
        assert_ne!(before, after);
        fs::write(dir.join("layer_04.tffpw"), b"another expert identity").unwrap();
        let added = sidecar_identity(dir, [0u8; 32]).unwrap();
        assert_ne!(added, after);
    }

    fn checkpoint(dir: &Path) {
        fs::write(dir.join("config.json"), b"{}").unwrap();
        let head = r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = Vec::with_capacity(8 + head.len() + 1);
        bytes.extend_from_slice(&(head.len() as u64).to_le_bytes());
        bytes.extend_from_slice(head.as_bytes());
        bytes.push(9);
        fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    fn record(dir: &Path, name: &str, magic: u32) {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&1u32.to_le_bytes());
        fs::write(dir.join(name), bytes).unwrap();
    }

    // Test-local mirror of `cuda_tfq3.zig:78-82` / `cuda_tfq5.zig:10-19`
    // and `cuda/tfq3_format.zig:231-281` (the TFQ detection the identity
    // tests pass as `is_tfq`; the CUDA loader module itself is unported).
    fn has_file(dir: &Path, rel: &str) -> bool {
        dir.join(rel).exists()
    }

    fn has_records(dir: &Path, file: &str, magic: u32) -> bool {
        let Ok(bytes) = fs::read(dir.join(file)) else {
            return false;
        };
        if bytes.len() < 16 {
            return false;
        }
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let count_at = if magic == MAGIC_LAYER { 3 } else { 2 };
        word(0) == magic && word(1) == FORMAT_VERSION && word(count_at) != 0
    }

    fn is_tfq5(dir: &Path) -> bool {
        if !dir.join("pw_v5_tables.bin").is_file() {
            return false;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return false;
        };
        entries.flatten().any(|entry| {
            let Ok(kind) = entry.file_type() else {
                return false;
            };
            (kind.is_file() || kind.is_symlink())
                && entry.file_name().to_string_lossy().ends_with(".tffp5")
        })
    }

    fn is_tfq3(dir: &Path) -> bool {
        if is_tfq5(dir) {
            return true;
        }
        let has_tbl = has_file(dir, "pw_v3_tables.bin") || has_file(dir, "pw_v4_e8p_tables.bin");
        if !has_tbl {
            return false;
        }
        if has_records(dir, "nonmoe.tffpw", MAGIC_NONMOE) {
            return true;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return false;
        };
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|entry| {
                let kind = entry.file_type().ok()?;
                if !kind.is_file() && !kind.is_symlink() {
                    return None;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                (name.ends_with(".tffpw") && name.starts_with("layer_")).then_some(name)
            })
            .collect();
        names.sort();
        names.iter().any(|name| has_records(dir, name, MAGIC_LAYER))
    }

    fn digest(dir: &Path, world: usize) -> Result<[u8; 32], Error> {
        of(dir, world, is_tfq3(dir))
    }

    /// Upstream: `cuda_checkpoint_identity_test.zig:32`'s walk.
    #[test]
    fn cuda_tfq3_every_tp_table_and_shard_content_binds_identity_tp1_remains_main() {
        let tmp = TempDir::new("tables-shards");
        let dir = tmp.path();
        checkpoint(dir);
        let main = crate::cuda_ranks::artifact(dir).unwrap();
        let files = [
            "pw_v3_tables.bin",
            "pw_v4_e8p_tables.bin",
            "pw_v5_tables.bin",
            "nonmoe.tffpw",
            "layer_03.tffpw",
            "moe_L03.tffp5",
            "dense.tffp5",
        ];
        for name in &files[0..3] {
            fs::write(dir.join(name), b"synthetic tables").unwrap();
        }
        record(dir, "nonmoe.tffpw", MAGIC_NONMOE);
        record(dir, "layer_03.tffpw", MAGIC_LAYER);
        for name in &files[5..] {
            fs::write(dir.join(name), b"synthetic shard").unwrap();
        }
        assert!(is_tfq3(dir));
        for name in files {
            let before = digest(dir, 2).unwrap();
            let old = fs::read(dir.join(name)).unwrap();
            let mut edited = old.clone();
            *edited.last_mut().unwrap() ^= 1;
            fs::write(dir.join(name), &edited).unwrap();
            let after = digest(dir, 2).unwrap();
            assert_ne!(before, after, "{name}");
            assert_eq!(after, digest(dir, 4).unwrap());
            assert_eq!(main, digest(dir, 1).unwrap());
            assert_eq!(main, of(dir, 4, false).unwrap());
            fs::write(dir.join(name), &old).unwrap();
            assert_eq!(before, digest(dir, 2).unwrap());
        }
    }

    /// Upstream: `cuda_checkpoint_identity_test.zig:63`'s walk.
    #[test]
    fn cuda_tfq3_tfq4_and_tfq5_without_v3_tables_bind_their_own_sidecars() {
        for table in ["pw_v4_e8p_tables.bin", "pw_v5_tables.bin"] {
            let tmp = TempDir::new("tables-only");
            let dir = tmp.path();
            checkpoint(dir);
            fs::write(dir.join(table), b"synthetic table").unwrap();
            let shard = if table == "pw_v5_tables.bin" {
                "moe_L03.tffp5"
            } else {
                "layer_03.tffpw"
            };
            record(dir, shard, MAGIC_LAYER);
            assert!(is_tfq3(dir));
            let before = digest(dir, 2).unwrap();
            fs::write(dir.join(table), b"SYNTHETIC table").unwrap();
            let table_changed = digest(dir, 2).unwrap();
            assert_ne!(before, table_changed);
            let mut changed = fs::read(dir.join(shard)).unwrap();
            assert_eq!(changed.len(), 16);
            *changed.last_mut().unwrap() ^= 1;
            fs::write(dir.join(shard), &changed).unwrap();
            assert!(is_tfq3(dir));
            let shard_changed = digest(dir, 2).unwrap();
            assert_ne!(table_changed, shard_changed);
        }
    }

    /// Upstream: `cuda_checkpoint_identity_test.zig:90`'s walk.
    #[test]
    fn cuda_tfq3_non_tfq_and_orphan_tables_keep_main_identity_at_tp1_tp2_tp4() {
        let tmp = TempDir::new("orphans");
        let dir = tmp.path();
        checkpoint(dir);
        let main = crate::cuda_ranks::artifact(dir).unwrap();
        for name in [
            "pw_v3_tables.bin",
            "pw_v4_e8p_tables.bin",
            "pw_v5_tables.bin",
        ] {
            fs::write(dir.join(name), b"orphan tables").unwrap();
            assert!(!is_tfq3(dir));
            for world in [1usize, 2, 4] {
                assert_eq!(main, digest(dir, world).unwrap());
            }
        }
    }

    /// Upstream: `cuda_checkpoint_identity_test.zig:104`'s walk.
    #[test]
    fn cuda_tfq3_tp_identity_binds_sidecar_names_membership_and_not_checkpoint_folder() {
        let tmp = TempDir::new("membership");
        let dir = tmp.path();
        checkpoint(dir);
        fs::write(dir.join("pw_v3_tables.bin"), b"synthetic table").unwrap();
        record(dir, "nonmoe.tffpw", MAGIC_NONMOE);
        let before = digest(dir, 2).unwrap();
        fs::write(dir.join("extra.tffpw"), b"added shard").unwrap();
        let added = digest(dir, 2).unwrap();
        assert_ne!(before, added);
        fs::rename(dir.join("extra.tffpw"), dir.join("renamed.tffpw")).unwrap();
        let renamed = digest(dir, 2).unwrap();
        assert_ne!(added, renamed);
        fs::remove_file(dir.join("renamed.tffpw")).unwrap();
        assert_eq!(before, digest(dir, 2).unwrap());
        fs::write(dir.join("unrelated.bin"), b"ignored").unwrap();
        fs::create_dir(dir.join("ignored.tffp5")).unwrap();
        assert_eq!(before, digest(dir, 2).unwrap());
        let copy = dir.join("copy");
        fs::create_dir(&copy).unwrap();
        for name in [
            "config.json",
            "model.safetensors",
            "pw_v3_tables.bin",
            "nonmoe.tffpw",
        ] {
            fs::write(copy.join(name), fs::read(dir.join(name)).unwrap()).unwrap();
        }
        assert_eq!(before, digest(&copy, 2).unwrap());
    }
}
