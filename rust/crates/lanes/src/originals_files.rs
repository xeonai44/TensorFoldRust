//! The file work the snapshot and the rollback share: clones, hashed copies,
//! whole writes and synced folders.
//!
//! Port of `zig/src/core/originals_files.zig` (119 lines). The allocator
//! arguments are gone; paths are Rust `Path`s and the errors keep upstream's
//! names (`ReadFailed`, `WriteFailed`, `RenameFailed`, `CloneFailed`,
//! `ShardWrite`). `writeWhole` still publishes through the port's exclusive
//! sibling stage + rename (`tensorfold_core::atomic_file::replace`).

use crate::originals::Error;
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// Bytes a read or write moves at a time. Upstream: `chunk`
/// (originals_files.zig:8).
const CHUNK: usize = 4 << 20;
const FILE_MODE: u32 = 0o644;

fn c_path(path: &Path) -> Option<CString> {
    CString::new(path.as_os_str().as_bytes()).ok()
}

/// The folder at `path` opened to read (a descriptor to lock or sync),
/// negative when it cannot be. Upstream: `openFolder` (originals_files.zig:13)
/// — `O_RDONLY | O_DIRECTORY | O_CLOEXEC`.
pub fn open_folder(path: &Path) -> libc::c_int {
    let Some(path) = c_path(path) else {
        return -1;
    };
    // SAFETY: `path` is a valid NUL-terminated string; O_CREAT is not set so
    // the optional mode argument is unused, and `open` only opens the folder.
    unsafe {
        libc::open(
            path.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            0,
        )
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn clonefile(
        src: *const libc::c_char,
        dst: *const libc::c_char,
        flags: u32,
    ) -> libc::c_int;
}

/// A clone of `src` at the new path `dst` (true), or false where this file
/// system makes no clones. Upstream: `clone` (originals_files.zig:22).
///
/// # Errors
/// [`Error::CloneFailed`] when the file system refused a clone for a reason
/// other than not supporting it.
pub fn clone(src: &Path, dst: &Path) -> Result<bool, Error> {
    #[cfg(target_os = "macos")]
    {
        const CLONE_NOFOLLOW: u32 = 1;
        let src = c_path(src).ok_or(Error::CloneFailed)?;
        let dst = c_path(dst).ok_or(Error::CloneFailed)?;
        // SAFETY: both paths are valid NUL-terminated strings; `clonefile`
        // only copies `src` to the new path `dst` without following links.
        let rc = unsafe { clonefile(src.as_ptr(), dst.as_ptr(), CLONE_NOFOLLOW) };
        if rc == 0 {
            return Ok(true);
        }
        let errno = io::Error::last_os_error().raw_os_error();
        Ok(matches!(
            errno,
            Some(libc::EOPNOTSUPP | libc::EXDEV | libc::EINVAL)
        ))
    }
    #[cfg(target_os = "linux")]
    {
        // Linux's _IOW(0x94, 9, int). Upstream: `ficlone`.
        const FICLONE: libc::c_ulong = 0x4004_9409;
        let src = c_path(src).ok_or(Error::ReadFailed)?;
        let dst_c = c_path(dst).ok_or(Error::WriteFailed)?;
        // SAFETY: `src` is a valid NUL-terminated string; open only reads the
        // source descriptor (CLOEXEC keeps it out of child processes).
        let input = unsafe {
            libc::open(
                src.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
                0,
            )
        };
        if input < 0 {
            return Err(Error::ReadFailed);
        }
        // SAFETY: `dst_c` is a valid NUL-terminated string; the flags create a
        // new 0644 file exclusively, so an existing path is never truncated.
        let output = unsafe {
            libc::open(
                dst_c.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC,
                FILE_MODE as libc::mode_t,
            )
        };
        if output < 0 {
            // SAFETY: `input` is an open descriptor owned by this call.
            unsafe { libc::close(input) };
            return Err(Error::WriteFailed);
        }
        // SAFETY: both descriptors are open and owned by this call; the
        // FICLONE ioctl clones the source's extents into the destination.
        let rc = unsafe { libc::ioctl(output, FICLONE, input) };
        let errno = if rc == 0 {
            None
        } else {
            io::Error::last_os_error().raw_os_error()
        };
        // SAFETY: both descriptors are open and not used afterwards.
        unsafe {
            libc::close(input);
            libc::close(output);
        }
        if rc == 0 {
            return Ok(true);
        }
        let _ = std::fs::remove_file(dst);
        // EPERM: a container's seccomp or AppArmor policy (LXC) refuses the
        // ioctl itself; copy instead.
        Ok(matches!(
            errno,
            Some(
                libc::EOPNOTSUPP
                    | libc::EXDEV
                    | libc::EINVAL
                    | libc::ENOTTY
                    | libc::ENOSYS
                    | libc::EBADF
                    | libc::EPERM
            )
        ))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (src, dst);
        Ok(false)
    }
}

/// The next bytes of `file` in `buf`, or None at its end.
/// Upstream: `readSome` (originals_files.zig:85).
fn read_some(file: &mut File, buf: &mut [u8]) -> Result<Option<usize>, Error> {
    loop {
        match file.read(buf) {
            Ok(0) => return Ok(None),
            Ok(n) => return Ok(Some(n)),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(Error::ReadFailed),
        }
    }
}

/// SHA-256 of the file at `path`. Upstream: `hashFile` (originals_files.zig:54).
///
/// # Errors
/// [`Error::ReadFailed`] when the file cannot be opened or read.
pub fn hash_file(path: &Path) -> Result<[u8; 32], Error> {
    let mut file = File::open(path).map_err(|_| Error::ReadFailed)?;
    let mut buf = vec![0u8; CHUNK];
    let mut h = Sha256::new();
    while let Some(n) = read_some(&mut file, &mut buf)? {
        h.update(&buf[..n]);
    }
    Ok(h.finalize().into())
}

/// `src` copied to the new file `dst`, synced; the SHA-256 of the bytes read
/// from `src`. Upstream: `copyHashed` (originals_files.zig:66).
///
/// # Errors
/// [`Error::ReadFailed`] or [`Error::WriteFailed`].
pub fn copy_hashed(src: &Path, dst: &Path) -> Result<[u8; 32], Error> {
    let mut input = File::open(src).map_err(|_| Error::ReadFailed)?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(FILE_MODE)
        .open(dst)
        .map_err(|_| Error::WriteFailed)?;
    let mut buf = vec![0u8; CHUNK];
    let mut h = Sha256::new();
    while let Some(n) = read_some(&mut input, &mut buf)? {
        h.update(&buf[..n]);
        output
            .write_all(&buf[..n])
            .map_err(|_| Error::WriteFailed)?;
    }
    output.sync_all().map_err(|_| Error::WriteFailed)?;
    Ok(h.finalize().into())
}

/// `bytes` to `path` through an exclusively created sibling file, synced,
/// then renamed over it. Upstream: `writeWhole` (originals_files.zig:105).
///
/// # Errors
/// [`Error::ShardWrite`] when the atomic-file stage or rename fails.
pub fn write_whole(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    tensorfold_core::atomic_file::replace(path, &[bytes]).map_err(|_| Error::ShardWrite)
}

/// Rename `from` over `to`. Upstream: `rename` (originals_files.zig:109).
///
/// # Errors
/// [`Error::RenameFailed`].
pub fn rename(from: &Path, to: &Path) -> Result<(), Error> {
    std::fs::rename(from, to).map_err(|_| Error::RenameFailed)
}

/// The folder's entries made durable (best effort: a file system that cannot
/// sync a folder still has them). Upstream: `syncDir` (originals_files.zig:114).
pub fn sync_dir(dir: &Path) {
    let fd = open_folder(dir);
    if fd < 0 {
        return;
    }
    // SAFETY: `fd` is an open directory descriptor owned by this call; fsync
    // and close only act on it, and a failed fsync is ignored best-effort.
    unsafe {
        let _ = libc::fsync(fd);
        let _ = libc::close(fd);
    }
}
