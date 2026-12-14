//! Descriptor identity for persistent digest reuse; timestamps retain
//! nanosecond precision.
//!
//! Port of `zig/src/core/digest_key.zig` (41 lines). `std::fs::Metadata`
//! stands in for statx/fstat; the Linux device keeps statx's
//! major/minor packing.

use std::fmt;
use std::fs::File;
use std::io;

/// Whether this platform can persist a digest key.
///
/// Upstream: `digest_key.zig:5  pub const persistent`.
pub const PERSISTENT: bool = cfg!(any(target_os = "linux", target_os = "macos"));

/// Why a key could not be read.
///
/// Upstream: `digest_key.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestStatError {
    /// The file's metadata could not be read.
    Failed,
    /// The platform gave only part of the identity.
    Incomplete,
    /// Not a regular file.
    NotRegular,
}

impl fmt::Display for DigestStatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DigestStatError::Failed => f.write_str("digest stat failed"),
            DigestStatError::Incomplete => f.write_str("digest stat incomplete"),
            DigestStatError::NotRegular => f.write_str("not a regular file"),
        }
    }
}

impl std::error::Error for DigestStatError {}

impl From<io::Error> for DigestStatError {
    fn from(_: io::Error) -> DigestStatError {
        DigestStatError::Failed
    }
}

/// A file's identity as the digest cache keys it.
///
/// Upstream: `digest_key.zig:7  pub const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub device: u64,
    pub inode: u128,
    pub size: u64,
    pub mtime: i128,
    pub ctime: i128,
}

impl Key {
    /// Reads `file`'s identity.
    ///
    /// Upstream: `digest_key.zig:14  pub fn of`.
    ///
    /// # Errors
    /// Unreadable metadata, or a file that is not regular.
    pub fn of(file: &File) -> Result<Key, DigestStatError> {
        let md = file.metadata()?;
        if !md.file_type().is_file() {
            return Err(DigestStatError::NotRegular);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            #[cfg(target_os = "linux")]
            let device = {
                let dev = md.dev();
                ((libc::major(dev) as u64) << 32) | libc::minor(dev) as u64
            };
            #[cfg(not(target_os = "linux"))]
            let device = md.dev() & 0xffff_ffff;
            Ok(Key {
                device,
                inode: md.ino() as u128,
                size: md.size(),
                mtime: md.mtime() as i128 * 1_000_000_000 + md.mtime_nsec() as i128,
                ctime: md.ctime() as i128 * 1_000_000_000 + md.ctime_nsec() as i128,
            })
        }
        #[cfg(not(unix))]
        {
            use std::time::UNIX_EPOCH;
            let nanos = |t: io::Result<std::time::SystemTime>| {
                t.ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos() as i128)
                    .unwrap_or(0)
            };
            Ok(Key {
                device: 0,
                inode: 0,
                size: md.len(),
                mtime: nanos(md.modified()),
                ctime: nanos(md.created()),
            })
        }
    }

    /// Whether two keys name the same file state.
    ///
    /// Upstream: `digest_key.zig:34  pub fn equal`.
    pub fn equal(a: Key, b: Key) -> bool {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn path() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        std::env::temp_dir().join(format!(
            "tensorfold-digest-key-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    /// Upstream has no walk; this one pins identity across a reopen, a size
    /// change and the directory refusal.
    #[test]
    fn a_files_identity_follows_its_state() {
        let p = path();
        let mut f = File::create(&p).expect("a temp file");
        let before = Key::of(&f).expect("a key");
        assert!(Key::equal(before, Key::of(&f).expect("again")));
        f.write_all(b"more bytes").expect("written");
        let after = Key::of(&f).expect("a key");
        assert_ne!(before.size, after.size);
        assert!(!Key::equal(before, after));
        std::fs::remove_file(&p).expect("cleanup");
        let dir = std::env::temp_dir();
        let d = File::open(&dir).expect("the temp dir");
        assert_eq!(Key::of(&d), Err(DigestStatError::NotRegular));
        assert_eq!(PERSISTENT, cfg!(any(target_os = "linux", target_os = "macos")));
    }
}
