//! Bounded file-work stripes coordinate duplicate hashes; the index lock
//! protects only metadata transactions.
//!
//! Port of `zig/src/core/digest_lock.zig` (44 lines). Upstream takes
//! `std.c.pthread_mutex_t` when [`digest_key::PERSISTENT`] and an unused `u8`
//! otherwise; the port uses `std::sync::Mutex` on every host (it guards the
//! same process-wide stripes and costs one uncontended lock where upstream's
//! type is a byte). The file lock is `flock(LOCK_EX)`, the blocking exclusive
//! form of the `file.lock(.exclusive)` upstream calls; the workspace's MSRV
//! (1.85) predates std's `File::lock` (1.89), so it is the one commented
//! `unsafe` call, as `disk_namespace.rs` already takes `flock` (ADR-063). The
//! stripe hash keeps upstream's little-endian device/inode bytes through the
//! ported `Wyhash`.

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use crate::digest_key;
use crate::wyhash::Wyhash;

/// The bounded work stripes.
///
/// Upstream: `digest_lock.zig:5  pub const stripes`.
pub const STRIPES: usize = 64;

/// The metadata transaction's lock.
///
/// Upstream: `digest_lock.zig:6  var index_mutex`.
static INDEX_MUTEX: Mutex<()> = Mutex::new(());

/// The file-work stripes' locks.
///
/// Upstream: `digest_lock.zig:7  var work_mutexes`.
static WORK_MUTEXES: [Mutex<()>; STRIPES] = [const { Mutex::new(()) }; STRIPES];

/// Why a guard could not be taken.
#[derive(Debug)]
pub enum DigestLockError {
    /// The lock could not be taken (upstream's `error.DigestLockFailed`).
    DigestLockFailed,
    /// The lock directory or file could not be made or opened.
    Io(std::io::Error),
}

impl std::fmt::Display for DigestLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DigestLockError::DigestLockFailed => f.write_str("DigestLockFailed"),
            DigestLockError::Io(e) => write!(f, "the lock's file work failed: {e}"),
        }
    }
}

impl std::error::Error for DigestLockError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DigestLockError::DigestLockFailed => None,
            DigestLockError::Io(e) => Some(e),
        }
    }
}

impl From<std::io::Error> for DigestLockError {
    fn from(e: std::io::Error) -> Self {
        DigestLockError::Io(e)
    }
}

/// The stripe a key works on: the little-endian device and inode bytes hashed
/// with Wyhash and taken mod the stripe count.
///
/// Upstream: `digest_lock.zig:9  pub fn stripe`.
pub fn stripe(key: digest_key::Key) -> usize {
    let mut bytes = [0u8; 24];
    bytes[0..8].copy_from_slice(&key.device.to_le_bytes());
    bytes[8..24].copy_from_slice(&key.inode.to_le_bytes());
    (Wyhash::hash(0, &bytes) % STRIPES as u64) as usize
}

/// The stripe's lock, or the index's when `slot` is `None`.
fn lock_for(slot: Option<usize>) -> &'static Mutex<()> {
    match slot {
        Some(i) => &WORK_MUTEXES[i],
        None => &INDEX_MUTEX,
    }
}

/// Take the lock file's exclusive, blocking lock.
#[cfg(unix)]
fn lock_exclusive(file: &File) -> Result<(), DigestLockError> {
    use std::os::fd::AsRawFd;
    // SAFETY: `file` owns the descriptor for the whole call and `flock` only
    // reads it.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
        return Err(DigestLockError::DigestLockFailed);
    }
    Ok(())
}

/// Other hosts have no lock call the port can rely on; upstream's guard is
/// only built where `digest_key::PERSISTENT`, and so is this path's caller.
#[cfg(not(unix))]
fn lock_exclusive(_: &File) -> Result<(), DigestLockError> {
    Err(DigestLockError::DigestLockFailed)
}

/// A held stripe: the process lock, the lock file and the directory it lives
/// in.
///
/// Upstream: `digest_lock.zig:16  pub const Guard`.
pub struct Guard {
    /// The lock file; closing it releases the file lock.
    file: File,
    /// The process lock, held until the guard is dropped.
    mutex: MutexGuard<'static, ()>,
}

impl Guard {
    /// Take stripe `slot`'s guard (or the index's), creating the lock
    /// directory and file if needed and waiting for the exclusive file lock.
    ///
    /// Upstream: `digest_lock.zig:21  pub fn open`.
    pub fn open(root: &Path, slot: Option<usize>) -> Result<Guard, DigestLockError> {
        let mutex = lock_for(slot).lock().unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(root)?;
        let path = match slot {
            Some(i) => root.join(format!("hash-{i:02}.lock")),
            None => root.join("index.lock"),
        };
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        lock_exclusive(&file)?;
        Ok(Guard { file, mutex })
    }

    /// Close the lock file and unlock, in upstream's order.
    ///
    /// Upstream: `digest_lock.zig:39  pub fn close`.
    pub fn close(self) {
        // the file closes here (releasing its lock), then the process lock
        drop(self.file);
        drop(self.mutex);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(device: u64, inode: u128) -> digest_key::Key {
        digest_key::Key {
            device,
            inode,
            size: 0,
            mtime: 0,
            ctime: 0,
        }
    }

    /// Every key lands on a stripe, and the same key always lands on the
    /// same one.
    #[test]
    fn a_key_lands_on_one_of_the_stripes_and_keeps_landing_there() {
        for device in [0u64, 1, 0x1234_5678_9abc_def0] {
            for inode in [0u128, 1, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10] {
                let k = key(device, inode);
                let s = stripe(k);
                assert!(s < STRIPES);
                assert_eq!(s, stripe(k));
            }
        }
        // the little-endian device and inode bytes, hashed with Wyhash
        let k = key(7, 9);
        let mut bytes = 7u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(&9u128.to_le_bytes());
        assert_eq!(
            stripe(k),
            (Wyhash::hash(0, &bytes) % STRIPES as u64) as usize
        );
    }

    /// A guard makes its lock file and can be taken again once closed; two
    /// different stripes are independent.
    #[test]
    fn a_guard_makes_its_lock_file_and_can_be_taken_again_after_close() {
        let dir = std::env::temp_dir().join(format!("tf-digest-lock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let g = Guard::open(&dir, Some(3)).expect("an empty folder takes the stripe");
        assert!(dir.join("hash-03.lock").is_file());
        let other = Guard::open(&dir, Some(4)).expect("another stripe is independent");
        other.close();
        g.close();
        let again = Guard::open(&dir, Some(3)).expect("the stripe is free again");
        again.close();
        let index = Guard::open(&dir, None).expect("the index lock has its own file");
        assert!(dir.join("index.lock").is_file());
        index.close();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
