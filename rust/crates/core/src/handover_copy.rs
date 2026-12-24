//! #2349: listed store files copied from no-follow fds into a private 0700
//! tree; the digest is of those bytes.
//!
//! Port of `zig/src/core/handover_copy.zig` (109 lines). The descriptor
//! checks read `MetadataExt`, the no-follow opens pass `O_NOFOLLOW` (libc), and
//! the random directory name comes from /dev/urandom, as `rank_key` reads it.
//! ADR-064 records the semantics the port keeps.

use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Why a handover copy was refused.
///
/// Upstream: `handover_copy.zig:8  const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HandoverCorrupt,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HandoverCorrupt")
    }
}

impl std::error::Error for Error {}

/// A copied file: the sha256 of its bytes and how many there were.
///
/// Upstream: `handover_copy.zig:10  pub const Hashed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hashed {
    pub digest: [u8; 32],
    pub bytes: u64,
}

/// This process's uid.
fn uid() -> u32 {
    // Safety: getuid always succeeds and has no preconditions.
    unsafe { libc::getuid() }
}

/// The handovers root: this uid, no group/world write. Files and id dirs
/// still refuse every group/world bit.
///
/// Upstream: `handover_copy.zig:13  pub fn rootOwned`.
///
/// # Errors
/// [`Error::HandoverCorrupt`] when the descriptor is another user's or
/// group/world writable.
pub fn root_owned(fd: &File) -> Result<(), Error> {
    let st = fd.metadata().map_err(|_| Error::HandoverCorrupt)?;
    if st.uid() != uid() || st.mode() & 0o022 != 0 {
        return Err(Error::HandoverCorrupt);
    }
    Ok(())
}

/// A file's owner-only check: this uid, no group/world bit at all.
///
/// Upstream: `handover_copy.zig:77  fn owned`.
fn owned(fd: &File) -> Result<(), Error> {
    let st = fd.metadata().map_err(|_| Error::HandoverCorrupt)?;
    if st.uid() != uid() || st.mode() & 0o077 != 0 {
        return Err(Error::HandoverCorrupt);
    }
    Ok(())
}

/// Random bytes for a directory name, from /dev/urandom.
fn random_bytes(out: &mut [u8]) -> Result<(), Error> {
    let mut f = File::open("/dev/urandom").map_err(|_| Error::HandoverCorrupt)?;
    f.read_exact(out).map_err(|_| Error::HandoverCorrupt)
}

/// Lowercase hex of `bytes`, as `std.fmt.bytesToHex` writes it.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// A fresh `.i-<32 hex>` directory under `parent_path`, mode 0700, never
/// replacing an existing name.
///
/// Upstream: `handover_copy.zig:28  pub fn make`.
///
/// # Errors
/// [`Error::HandoverCorrupt`] when the parent is not this user's private
/// directory, when no random name could be made, or when the directory cannot
/// be created or locked down.
pub fn make(parent_path: &Path) -> Result<PathBuf, Error> {
    let parent = File::open(parent_path).map_err(|_| Error::HandoverCorrupt)?;
    root_owned(&parent)?;
    let mut rnd = [0u8; 16];
    random_bytes(&mut rnd)?;
    let name = format!(".i-{}", hex(&rnd));
    let path = parent_path.join(&name);
    // create_dir honours the umask, so the mode is set right after (as
    // upstream's fchmod does) and the directory is removed if that fails.
    std::fs::create_dir(&path).map_err(|_| Error::HandoverCorrupt)?;
    if std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).is_err() {
        let _ = std::fs::remove_dir_all(&path);
        return Err(Error::HandoverCorrupt);
    }
    Ok(path)
}

/// Remove an import copy tree.
///
/// Upstream: `handover_copy.zig:49  pub fn drop`.
pub fn drop(path: PathBuf) {
    let _ = std::fs::remove_dir_all(&path);
}

/// How many `.i-` names sit in `parent` (import copies; none should remain
/// after deinit).
///
/// Upstream: `handover_copy.zig:55  pub fn leftovers`.
///
/// # Errors
/// The directory's own I/O error.
pub fn leftovers(parent: &Path) -> std::io::Result<usize> {
    let mut n = 0;
    for e in std::fs::read_dir(parent)? {
        let e = e?;
        if e.file_name().to_string_lossy().starts_with(".i-") {
            n += 1;
        }
    }
    Ok(n)
}

/// `name` in `src` opened with no follow, owner-only, read once: those bytes
/// hashed and written into `dest`.
///
/// Upstream: `handover_copy.zig:67  pub fn file`.
///
/// # Errors
/// [`Error::HandoverCorrupt`] for a link or non-private source, an existing
/// destination name, a failed read or write, or more than `most` bytes.
pub fn file(src: &Path, name: &str, dest: &Path, most: u64) -> Result<Hashed, Error> {
    let src_dir = File::open(src).map_err(|_| Error::HandoverCorrupt)?;
    let dest_dir = File::open(dest).map_err(|_| Error::HandoverCorrupt)?;
    file_in(&src_dir, name, &dest_dir, most)
}

/// A directory name as a C string, refusing an interior NUL.
fn c_name(name: &str) -> Result<CString, Error> {
    CString::new(name).map_err(|_| Error::HandoverCorrupt)
}

/// `name` in `dir` opened with no follow.
fn open_nofollow_at(dir: &File, name: &str) -> Result<File, Error> {
    let c = c_name(name)?;
    // Safety: `dir` is an open descriptor and `c` is NUL-terminated for the
    // duration of the call; the returned descriptor is owned by the File.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(Error::HandoverCorrupt);
    }
    // Safety: `fd` is a fresh non-negative descriptor from openat.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// `name` in `dir` created exclusively (never replacing an existing name).
fn create_exclusive_at(dir: &File, name: &str) -> Result<File, Error> {
    let c = c_name(name)?;
    // Safety: `dir` is an open descriptor and `c` is NUL-terminated; the
    // returned descriptor is owned by the File.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC,
            0o600,
        )
    };
    if fd < 0 {
        return Err(Error::HandoverCorrupt);
    }
    // Safety: `fd` is a fresh non-negative descriptor from openat.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// [`file`] from already-open directory descriptors: the source and
/// destination trees cannot be swapped by path between the open and the copy.
///
/// Upstream: `handover_copy.zig:67  pub fn file`.
///
/// # Errors
/// [`Error::HandoverCorrupt`] for a link or non-private source, an existing
/// destination name, a failed read or write, or more than `most` bytes.
pub fn file_in(
    src_dir: &File,
    name: &str,
    dest_dir: &File,
    most: u64,
) -> Result<Hashed, Error> {
    let mut f = open_nofollow_at(src_dir, name)?;
    owned(&f)?;
    let mut out = create_exclusive_at(dest_dir, name)?;
    out.set_permissions(std::fs::Permissions::from_mode(0o600))
        .map_err(|_| Error::HandoverCorrupt)?;
    hash_write(&mut f, &mut out, most)
}

/// Hash `src` into `dest` at the same offsets, refusing more than `most`
/// bytes.
///
/// Upstream: `handover_copy.zig:92  fn hashWrite`.
fn hash_write(src: &mut File, dest: &mut File, most: u64) -> Result<Hashed, Error> {
    let mut buf = vec![0u8; 1 << 20];
    let mut h = Sha256::new();
    let mut bytes: u64 = 0;
    loop {
        let n = src
            .read_at(&mut buf, bytes)
            .map_err(|_| Error::HandoverCorrupt)?;
        if n == 0 {
            break;
        }
        if bytes + n as u64 > most {
            return Err(Error::HandoverCorrupt);
        }
        h.update(&buf[..n]);
        dest.write_all_at(&buf[..n], bytes)
            .map_err(|_| Error::HandoverCorrupt)?;
        bytes += n as u64;
    }
    Ok(Hashed {
        digest: h.finalize().into(),
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A private parent, one listed file, and its copy: the digest is of the
    /// source bytes and no import copy is left behind.
    #[test]
    fn a_listed_file_is_copied_hashed_and_dropped() {
        let parent =
            std::env::temp_dir().join(format!("tensorfold-handover-{}", std::process::id()));
        std::fs::create_dir_all(&parent).unwrap();
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o700)).unwrap();
        let src = parent.join("src");
        std::fs::create_dir(&src).unwrap();
        let data = b"handover bytes";
        std::fs::write(src.join("w"), data).unwrap();
        // the copy refuses a source with any group/world bit
        std::fs::set_permissions(src.join("w"), std::fs::Permissions::from_mode(0o600)).unwrap();
        let dest = make(&parent).unwrap();
        assert_eq!(dest.file_name().unwrap().to_string_lossy().len(), 35);
        let hashed = file(&src, "w", &dest, 1 << 20).unwrap();
        assert_eq!(hashed.bytes, data.len() as u64);
        let want: [u8; 32] = Sha256::digest(data).into();
        assert_eq!(hashed.digest, want);
        assert_eq!(std::fs::read(dest.join("w")).unwrap(), data,);
        // the destination is 0600 and the tree is 0700
        assert_eq!(
            std::fs::metadata(dest.join("w")).unwrap().mode() & 0o777,
            0o600
        );
        assert_eq!(std::fs::metadata(&dest).unwrap().mode() & 0o777, 0o700);
        assert_eq!(leftovers(&parent).unwrap(), 1);
        // an existing destination name is never replaced
        assert_eq!(
            file(&src, "w", &dest, 1 << 20).unwrap_err(),
            Error::HandoverCorrupt
        );
        // the size cap refuses
        let dest2 = make(&parent).unwrap();
        assert_eq!(
            file(&src, "w", &dest2, 3).unwrap_err(),
            Error::HandoverCorrupt
        );
        drop(dest2);
        drop(dest);
        assert_eq!(leftovers(&parent).unwrap(), 0);
        std::fs::remove_dir_all(&parent).unwrap();
    }
}
