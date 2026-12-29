//! Content identities for TFQ files outside the safetensors index; the disk tier checks the pre-load descriptors.
//!
//! Port of `zig/src/families/glm/cuda_page_identity.zig` (74 lines). Upstream
//! ships no inline test; the walks here are port-added against the exact
//! SHA-256 byte layout the Zig helper hashes.

use std::fs::{self, File};
use std::io;

use tensorfold_core::digest_cache::{self, Cache};
use tensorfold_core::digest_key::{self, Key};
use tensorfold_core::file_identity;
use tensorfold_core::sha2::{Digest, Sha256};

/// The page-identity refusals and the I/O, digest-cache, key and file-hash errors it propagates.
#[derive(Debug)]
pub enum Error {
    PageDiskTfqSourcesMissing,
    PageDiskTfqSourcesChanged,
    Io(io::Error),
    Digest(digest_cache::Error),
    Key(digest_key::DigestStatError),
    File(file_identity::IdentityError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::PageDiskTfqSourcesMissing => f.write_str("PageDiskTfqSourcesMissing"),
            Error::PageDiskTfqSourcesChanged => f.write_str("PageDiskTfqSourcesChanged"),
            Error::Io(e) => e.fmt(f),
            Error::Digest(e) => e.fmt(f),
            Error::Key(e) => e.fmt(f),
            Error::File(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<digest_cache::Error> for Error {
    fn from(e: digest_cache::Error) -> Error {
        Error::Digest(e)
    }
}

impl From<digest_key::DigestStatError> for Error {
    fn from(e: digest_key::DigestStatError) -> Error {
        Error::Key(e)
    }
}

impl From<file_identity::IdentityError> for Error {
    fn from(e: file_identity::IdentityError) -> Error {
        Error::File(e)
    }
}

fn weight(name: &str) -> bool {
    name.ends_with(".tffpw") || name.ends_with(".tffp5")
}

fn table(name: &str) -> bool {
    name.starts_with("pw_") && name.ends_with(".bin")
}

fn fingerprint(dir: &str, content: bool) -> Result<[u8; 32], Error> {
    let mut h = Sha256::new();
    h.update(if content {
        b"glm-page-extra-weights-v1"
    } else {
        b"glm-page-source-stamps-v1"
    });
    let mut names: Vec<String> = Vec::new();
    let mut weights = 0usize;
    let mut tables = 0usize;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !weight(&name) && !table(&name) {
            continue;
        }
        weights += usize::from(weight(&name));
        tables += usize::from(table(&name));
        names.push(name);
    }
    if weights == 0 || tables == 0 {
        return Err(Error::PageDiskTfqSourcesMissing);
    }
    names.sort();
    let root = if content {
        digest_cache::environment_root()?
    } else {
        None
    };
    let cache = Cache {
        root,
        limit: digest_cache::MAX_ENTRIES,
    };
    for name in &names {
        let f = File::open(std::path::Path::new(dir).join(name))?;
        h.update((name.len() as u64).to_ne_bytes());
        h.update(name.as_bytes());
        if content {
            // Reuse only a content-verified descriptor; a miss hashes all bytes and writes no cache record.
            let known = cache.lookup_file(&f)?;
            let digest = match known {
                Some(k) => k.value.sha256,
                None => file_identity::hash_file(&f, u64::MAX)?,
            };
            h.update(digest);
        } else {
            let key = Key::of(&f)?;
            h.update(key.device.to_ne_bytes());
            h.update(key.inode.to_ne_bytes());
            h.update(key.size.to_ne_bytes());
            h.update(key.mtime.to_ne_bytes());
            h.update(key.ctime.to_ne_bytes());
        }
    }
    Ok(h.finalize().into())
}

/// Upstream: `cuda_page_identity.zig:57  pub fn stamps`.
pub fn stamps(dir: &str) -> Result<[u8; 32], Error> {
    fingerprint(dir, false)
}

/// Inactive orphan tables never activate TFQ or affect an ordinary checkpoint's namespace.
///
/// Upstream: `cuda_page_identity.zig:61  pub fn files`.
pub fn files(dir: &str, active: bool) -> Result<[u8; 32], Error> {
    if !active {
        let mut h = Sha256::new();
        h.update(b"glm-page-no-extra-weights-v1");
        return Ok(h.finalize().into());
    }
    fingerprint(dir, true)
}

/// Upstream: `cuda_page_identity.zig:69  pub fn checked`.
pub fn checked(dir: &str, before: [u8; 32]) -> Result<[u8; 32], Error> {
    if dir.is_empty() || before != stamps(dir)? {
        return Err(Error::PageDiskTfqSourcesChanged);
    }
    let digest = files(dir, true)?;
    if before != stamps(dir)? {
        return Err(Error::PageDiskTfqSourcesChanged);
    }
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-glm-page-identity-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Port-added: the source-stamp and content digests follow their exact
    /// byte layouts, and an inactive table identity ignores the folder.
    #[test]
    fn source_stamps_and_content_digests_follow_their_byte_layouts() {
        let dir = temp_dir();
        fs::write(dir.join("layer0.tffpw"), b"weights!").unwrap();
        fs::write(dir.join("extra.tffp5"), b"more").unwrap();
        fs::write(dir.join("pw_table.bin"), b"table").unwrap();
        // Files outside the weight/table shapes are ignored.
        fs::write(dir.join("notes.txt"), b"ignored").unwrap();
        let dir_text = dir.to_str().unwrap().to_string();
        let result = std::panic::catch_unwind(|| {
            let names = ["extra.tffp5", "layer0.tffpw", "pw_table.bin"];
            let mut expected_content = Sha256::new();
            expected_content.update(b"glm-page-extra-weights-v1");
            let mut expected_stamps = Sha256::new();
            expected_stamps.update(b"glm-page-source-stamps-v1");
            for name in names {
                let path = std::path::Path::new(&dir_text).join(name);
                let bytes = fs::read(&path).unwrap();
                expected_content.update((name.len() as u64).to_ne_bytes());
                expected_content.update(name.as_bytes());
                let mut digest = Sha256::new();
                digest.update(&bytes);
                let digest: [u8; 32] = digest.finalize().into();
                expected_content.update(digest);

                expected_stamps.update((name.len() as u64).to_ne_bytes());
                expected_stamps.update(name.as_bytes());
                let f = File::open(&path).unwrap();
                let key = Key::of(&f).unwrap();
                expected_stamps.update(key.device.to_ne_bytes());
                expected_stamps.update(key.inode.to_ne_bytes());
                expected_stamps.update(key.size.to_ne_bytes());
                expected_stamps.update(key.mtime.to_ne_bytes());
                expected_stamps.update(key.ctime.to_ne_bytes());
            }
            let want_content: [u8; 32] = expected_content.finalize().into();
            let want_stamps: [u8; 32] = expected_stamps.finalize().into();
            assert_eq!(stamps(&dir_text).unwrap(), want_stamps);
            assert_eq!(files(&dir_text, true).unwrap(), want_content);
            let mut inactive = Sha256::new();
            inactive.update(b"glm-page-no-extra-weights-v1");
            let inactive: [u8; 32] = inactive.finalize().into();
            assert_eq!(files("", false).unwrap(), inactive);
            assert_eq!(files(&dir_text, false).unwrap(), inactive);
            assert_eq!(checked(&dir_text, want_stamps).unwrap(), want_content);
            assert!(matches!(
                checked("", want_stamps),
                Err(Error::PageDiskTfqSourcesChanged)
            ));
            let mut wrong = want_stamps;
            wrong[0] ^= 1;
            assert!(matches!(
                checked(&dir_text, wrong),
                Err(Error::PageDiskTfqSourcesChanged)
            ));
            fs::remove_file(std::path::Path::new(&dir_text).join("pw_table.bin")).unwrap();
            assert!(matches!(
                stamps(&dir_text),
                Err(Error::PageDiskTfqSourcesMissing)
            ));
        });
        let _ = fs::remove_dir_all(&dir);
        result.unwrap();
    }
}
