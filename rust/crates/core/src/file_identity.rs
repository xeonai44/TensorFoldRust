//! Bounded fingerprints of serving code and external kernel files.
//!
//! Port of `zig/src/platform/file_identity.zig` (128 lines).

use sha2::{Digest, Sha256};
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// The file identity's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityError {
    IdentityFileTooLarge,
    IdentityFileChanged,
    Stopped,
    Io,
}

impl std::fmt::Display for IdentityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            IdentityError::IdentityFileTooLarge => "IdentityFileTooLarge",
            IdentityError::IdentityFileChanged => "IdentityFileChanged",
            IdentityError::Stopped => "Stopped",
            IdentityError::Io => "Io",
        })
    }
}

impl std::error::Error for IdentityError {}

impl From<std::io::Error> for IdentityError {
    fn from(_: std::io::Error) -> Self {
        IdentityError::Io
    }
}

/// What a hasher the binding takes offers (upstream's `h.update`).
pub trait Update {
    fn update(&mut self, bytes: &[u8]);
}

impl Update for Sha256 {
    fn update(&mut self, bytes: &[u8]) {
        Digest::update(self, bytes);
    }
}

impl Update for crate::wyhash::Wyhash {
    fn update(&mut self, bytes: &[u8]) {
        crate::wyhash::Wyhash::update(self, bytes);
    }
}

/// The file's stamps: size, inode, modification and change times.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stamps {
    size: u64,
    inode: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl Stamps {
    fn of(file: &File) -> Result<Stamps, IdentityError> {
        let m = file.metadata()?;
        Ok(Stamps {
            size: m.len(),
            inode: m.ino(),
            mtime: (m.mtime(), m.mtime_nsec()),
            ctime: (m.ctime(), m.ctime_nsec()),
        })
    }
}

/// A stat-validated digest cache (upstream file_identity.zig:4 Cache).
pub struct Cache {
    locked: AtomicBool,
    valid: bool,
    stamps: Stamps,
    digest: [u8; 32],
}

impl Default for Cache {
    fn default() -> Cache {
        Cache {
            locked: AtomicBool::new(false),
            valid: false,
            stamps: Stamps::default(),
            digest: [0; 32],
        }
    }
}

impl Cache {
    fn acquire(&self) {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }

    fn release(&self) {
        self.locked.store(false, Ordering::Release);
    }

    /// The cached SHA-256 when the file's stamps match; otherwise hashes it
    /// and refreshes the cache (upstream file_identity.zig:24 hashFile).
    pub fn hash_file(&mut self, file: &File, maximum: u64) -> Result<[u8; 32], IdentityError> {
        let st = Stamps::of(file)?;
        if st.size > maximum {
            return Err(IdentityError::IdentityFileTooLarge);
        }
        self.acquire();
        let hit = if self.valid && self.stamps == st {
            Some(self.digest)
        } else {
            None
        };
        self.release();
        if let Some(d) = hit {
            return Ok(d);
        }
        let computed = hash_until(file, maximum, None)?;
        let after = Stamps::of(file)?;
        if st != after {
            return Err(IdentityError::IdentityFileChanged);
        }
        self.acquire();
        self.valid = true;
        self.stamps = after;
        self.digest = computed;
        self.release();
        Ok(computed)
    }
}

static RUNNING_CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

/// The file at `path`, hashed through a process-wide cache.
pub fn hash(path: &std::path::Path, maximum: u64) -> Result<[u8; 32], IdentityError> {
    let file = File::open(path)?;
    let cache = RUNNING_CACHE.get_or_init(|| Mutex::new(Cache::default()));
    cache.lock().expect("the identity cache").hash_file(&file, maximum)
}

/// An open file's bytes, checked against its stamps across the read
/// (upstream file_identity.zig:59 hashFile).
pub fn hash_file(file: &File, maximum: u64) -> Result<[u8; 32], IdentityError> {
    hash_until(file, maximum, None)
}

/// `hash_file`, ending with `Stopped` at the next block once `stop` is set
/// (upstream file_identity.zig:64 hashUntil).
pub fn hash_until(
    file: &File,
    maximum: u64,
    stop: Option<&AtomicBool>,
) -> Result<[u8; 32], IdentityError> {
    let before = Stamps::of(file)?;
    if before.size > maximum {
        return Err(IdentityError::IdentityFileTooLarge);
    }
    let mut h = Sha256::new();
    let mut buf = [0u8; 32768];
    let mut at: u64 = 0;
    while at < before.size {
        if let Some(s) = stop {
            if s.load(Ordering::Acquire) {
                return Err(IdentityError::Stopped);
            }
        }
        let want = (buf.len() as u64).min(before.size - at) as usize;
        let n = file.read_at(&mut buf[..want], at)?;
        if n == 0 {
            return Err(IdentityError::IdentityFileChanged);
        }
        Digest::update(&mut h, &buf[..n]);
        at += n as u64;
    }
    let after = Stamps::of(file)?;
    if before != after {
        return Err(IdentityError::IdentityFileChanged);
    }
    Ok(h.finalize().into())
}

/// Bind a digest into a hasher (upstream file_identity.zig:85 bind).
pub fn bind(h: &mut impl Update, digest: [u8; 32]) {
    h.update(b"serving-binary-v1");
    h.update(&digest);
}

/// Bind the running binary's identity (upstream file_identity.zig:91
/// current).
pub fn current(h: &mut impl Update) -> Result<(), IdentityError> {
    bind(h, running()?);
    Ok(())
}

/// The running binary's SHA-256, stat-validated against its path
/// (upstream file_identity.zig:96 running).
pub fn running() -> Result<[u8; 32], IdentityError> {
    let path = std::env::current_exe()?;
    let file = File::open(&path)?;
    let cache = RUNNING_CACHE.get_or_init(|| Mutex::new(Cache::default()));
    cache
        .lock()
        .expect("the identity cache")
        .hash_file(&file, 1 << 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stat_validated_cache_reuses_an_unchanged_digest_and_invalidates_on_rewrite() {
        // upstream file_identity.zig:104's test
        let dir = std::env::temp_dir().join(format!("tf-ident-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bin");
        std::fs::write(&path, b"version-one").unwrap();
        let mut cache = Cache::default();
        let f1 = File::open(&path).unwrap();
        let d1 = cache.hash_file(&f1, 1 << 20).unwrap();
        let d2 = cache.hash_file(&f1, 1 << 20).unwrap();
        assert_eq!(d1, d2);
        std::fs::write(&path, b"version-two-longer").unwrap();
        let f2 = File::open(&path).unwrap();
        let d3 = cache.hash_file(&f2, 1 << 20).unwrap();
        let expected = hash_file(&f2, 1 << 20).unwrap();
        assert_ne!(d1, d3);
        assert_eq!(expected, d3);
        let r1 = running().unwrap();
        let r2 = running().unwrap();
        assert_eq!(r1, r2);
        // a stop flag ends the walk
        let stop = AtomicBool::new(true);
        assert_eq!(hash_until(&f2, 1 << 20, Some(&stop)), Err(IdentityError::Stopped));
        // a file past the bound refuses before reading
        assert_eq!(hash_file(&f2, 4), Err(IdentityError::IdentityFileTooLarge));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
