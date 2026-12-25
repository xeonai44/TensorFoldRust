//! The directory lease shared by serving, rollback and cache mutation;
//! closing it releases the OS lock.
//!
//! Port of `zig/src/platform/folder_lock.zig` (57 lines). The Windows lock
//! file (`win_lock.zig`) is not ported: on POSIX the folder itself is locked,
//! so this module is Unix's.

use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::Path;

/// The file Windows keeps a folder's lock in, inside the folder; POSIX locks
/// the folder itself.
///
/// Upstream: `folder_lock.zig:6  pub const lock_file`.
pub const LOCK_FILE: &str = ".tensorfold-lock";

/// Whether a folder entry is that lock file: no listing of the folder's own
/// files counts, sweeps or removes it.
///
/// Upstream: `folder_lock.zig:9  pub fn isLockFile`.
#[must_use]
pub fn is_lock_file(name: &str) -> bool {
    name == LOCK_FILE
}

/// Why a lease was not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Another lease (a process's or this one's) holds the folder.
    Busy,
    /// The folder cannot be opened or locked at all.
    Unlockable,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Busy => "the folder is held by another lease",
            Error::Unlockable => "the folder cannot be locked",
        })
    }
}

impl std::error::Error for Error {}

/// A held folder: the open descriptor keeps the OS lock until it closes.
///
/// Upstream: `folder_lock.zig:14  pub const Lease`.
#[derive(Debug)]
pub struct Lease {
    file: File,
}

impl Lease {
    /// Give the lock back (closing the descriptor is what releases it).
    ///
    /// Upstream: `folder_lock.zig:17  pub fn release`.
    pub fn release(self) {
        // Safety: the descriptor is open for the whole call; unlocking only
        // gives the advisory lock back.
        unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
        // The File's drop closes the descriptor.
    }
}

/// Hold a folder as a reader, or exclusively as a writer; fail rather than
/// wait on another process.
///
/// Upstream: `folder_lock.zig:24  pub fn hold`.
///
/// # Errors
/// [`Error::Busy`] when the folder is held the other way, [`Error::Unlockable`]
/// when it cannot be opened or locked.
pub fn hold(dir: &Path, exclusive: bool) -> Result<Lease, Error> {
    lock(dir, exclusive, false, false)
}

/// Check that a selected snapshot is a real folder before taking its lease.
///
/// Upstream: `folder_lock.zig:30  pub fn noFollow`.
///
/// # Errors
/// As [`hold`], with a symbolic link refused.
pub fn no_follow(dir: &Path) -> Result<Lease, Error> {
    lock(dir, true, true, false)
}

/// Hold a folder exclusively; `wait` waits for another process instead of
/// failing Busy.
///
/// Upstream: `folder_lock.zig:38  pub fn holdWriter`.
///
/// # Errors
/// As [`hold`], with a symbolic link refused.
pub fn hold_writer(path: &Path, wait: bool) -> Result<Lease, Error> {
    lock(path, true, true, wait)
}

fn lock(path: &Path, exclusive: bool, no_follow: bool, wait: bool) -> Result<Lease, Error> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut flags = libc::O_DIRECTORY;
    if no_follow {
        flags |= libc::O_NOFOLLOW;
    }
    // CLOEXEC is Rust's default for opened files.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(path)
        .map_err(|_| Error::Unlockable)?;
    let kind = if exclusive { libc::LOCK_EX } else { libc::LOCK_SH }
        | if wait { 0 } else { libc::LOCK_NB };
    loop {
        // Safety: the descriptor is open for the whole call; flock only takes
        // the advisory lock.
        let rc = unsafe { libc::flock(file.as_raw_fd(), kind) };
        if rc == 0 {
            return Ok(Lease { file });
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EWOULDBLOCK) => return Err(Error::Busy),
            _ => return Err(Error::Unlockable),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-folder-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The port adds this walk (upstream has none): readers share, a writer
    /// waits for none of them, and the lease releases by closing.
    #[test]
    fn readers_share_and_a_writer_takes_the_folder_alone() {
        let dir = scratch("lease");
        let a = hold(&dir, false).unwrap();
        let b = hold(&dir, false).unwrap(); // readers share
        assert_eq!(hold(&dir, true).err(), Some(Error::Busy));
        drop((a, b));
        // A concurrent `isolate` test forks in this multi-threaded test
        // process; a child forked while our reader descriptors were open
        // inherits copies of them until it exits. Retry briefly so the
        // close-releases assertion is not racing an unrelated fork.
        let w = {
            let mut acquired = None;
            for _ in 0..1000 {
                match hold(&dir, true) {
                    Ok(w) => {
                        acquired = Some(w);
                        break;
                    }
                    Err(Error::Busy) => std::thread::sleep(std::time::Duration::from_millis(1)),
                    Err(e) => panic!("writer lease failed: {e:?}"),
                }
            }
            acquired.expect("readers released their folder lease")
        };
        assert_eq!(hold(&dir, false).err(), Some(Error::Busy));
        w.release();
        assert!(hold(&dir, false).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A waiting writer takes the folder when the reader goes.
    #[test]
    fn a_waiting_writer_takes_the_folder_when_the_reader_goes() {
        let dir = scratch("wait");
        let reader = hold(&dir, false).unwrap();
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            reader.release();
        });
        let w = hold_writer(&dir, true).unwrap();
        t.join().unwrap();
        w.release();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A link is refused before its target is locked.
    #[test]
    fn no_follow_refuses_a_link() {
        let dir = scratch("link");
        let link = dir.with_extension("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert_eq!(no_follow(&link).err(), Some(Error::Unlockable));
        assert!(no_follow(&dir).is_ok());
        std::fs::remove_file(&link).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_lock_file_is_named_and_recognized() {
        assert!(is_lock_file(".tensorfold-lock"));
        assert!(!is_lock_file("model.safetensors"));
    }
}
