//! Captured CUDA serving identity covers the manifest and the cubins the loader
//! reads. Host-only port of `zig/src/cuda/aot_identity.zig` (45 lines); the
//! native binary identity still hashes its own state through `disk_identity`.

use crate::aot_host;
use std::path::Path;
use tensorfold_core::file_identity::{self, IdentityError, Update};
use tensorfold_core::wyhash::Wyhash;

/// Refusals of the captured-set identity hash: the manifest parse and the
/// cubin fingerprint (`file_identity.hash`).
#[derive(Debug)]
pub enum Error {
    Identity(IdentityError),
    Manifest(aot_host::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Identity(e) => write!(f, "{e}"),
            Error::Manifest(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// The captured set's serving key: Wyhash over the manifest's text and each
/// cubin it names by its SHA-256.
///
/// Upstream: `aot_identity.zig:8  pub fn hash`.
pub fn hash(dir: &Path) -> Result<u64, Error> {
    let mut h = Wyhash::init(0x616f74);
    write(&mut h, dir)?;
    Ok(h.final_())
}

/// The manifest's text, then each cubin it names by its SHA-256, into any
/// hasher with `update(bytes)`.
///
/// Upstream: `aot_identity.zig:16  pub fn write`. The deprecated manifest is
/// parsed by the ported `aot_host::parse_specs` (upstream `aot.parseSpecs`).
pub fn write(h: &mut impl Update, dir: &Path) -> Result<(), Error> {
    let manifest = dir.join("aot.json");
    let text =
        std::fs::read_to_string(&manifest).map_err(|_| Error::Identity(IdentityError::Io))?;
    let parsed = aot_host::parse_specs(&text).map_err(Error::Manifest)?;
    h.update(text.as_bytes());
    for k in &parsed.kernels {
        let cubin = dir.join("cubins").join(format!("{}.cubin", k.hash));
        let file = std::fs::File::open(&cubin).map_err(|_| Error::Identity(IdentityError::Io))?;
        let digest = file_identity::hash_file(&file, 1 << 26).map_err(Error::Identity)?;
        h.update(&digest);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir() -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tf-aot-identity-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cubins")).unwrap();
        TempDir(dir)
    }

    /// Mirrors `aot_identity.zig:28` "persistence identity: captured CUDA
    /// cubin replacement moves an unchanged manifest key".
    ///
    /// Labelled adaptation: `std.testing.tmpDir` becomes a unique directory
    /// under the system temp dir, and the manifest/cubin are written with
    /// `std::fs`; `file_identity::hash_file` hashes the open cubin without the
    /// process-wide running-binary cache (upstream `file_identity.hash` is
    /// likewise uncached).
    #[test]
    fn persistence_identity_cubin_replacement_moves_an_unchanged_manifest_key() {
        let tmp = temp_dir();
        let manifest = "{\"kernels\":[{\"fn\":\"f\",\"hash\":\"h\",\"name\":\"k\",\"num_warps\":4,\"params\":[],\"consts\":{}}]}";
        std::fs::write(tmp.0.join("aot.json"), manifest).unwrap();
        std::fs::write(tmp.0.join("cubins/h.cubin"), "first cubin").unwrap();
        let before = hash(&tmp.0).unwrap();
        assert_eq!(before, hash(&tmp.0).unwrap());
        std::fs::write(tmp.0.join("cubins/h.cubin"), "other cubin").unwrap();
        assert_ne!(before, hash(&tmp.0).unwrap());
        std::fs::remove_file(tmp.0.join("cubins/h.cubin")).unwrap();
        assert!(hash(&tmp.0).is_err());
    }
}
