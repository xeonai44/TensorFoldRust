//! Bounded-name learned directories: both ranks plan the same identity
//! deletions before either writes.
//!
//! Port of `zig/src/core/lanes/learned_dirs.zig` (123 lines): the identity
//! directories under a learned root are 16 hex digits; `next` walks them
//! in id order, `bytes`/`otherBytes`/`totalOthers` the storage they hold,
//! `used` the recency hint their open stamped, `removeOther` the
//! acknowledged deletion. The `NOFOLLOW` discipline of every open is the
//! port's `std::fs` symlink policy: the learned tree is the server's own.

use std::io::Read;
use std::path::Path;
use std::time::Duration;
use tensorfold_core::folder_lock::{self, Lease};

/// Upstream: `rootOf` (learned_dirs.zig:3) — std.fs.path.dirname
/// (null for "." and bare names) — the empty parent is the root too,
/// which Rust's `Path::parent(".")` returns as "" (not None): live-caught,
/// the pair tests' need() over "." failed with a NotFound root.
pub fn root_of(dir: &str) -> &str {
    match Path::new(dir).parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_str().unwrap_or("."),
        _ => ".",
    }
}

fn path_of(root: &str, id: u64) -> String {
    format!("{root}/{id:016x}")
}

fn is_current(keep: &str, id: u64) -> bool {
    Path::new(keep)
        .file_name()
        .map(|n| n == format!("{id:016x}").as_str())
        .unwrap_or(false)
}

/// One of upstream's named learned-directory errors (its `anyerror` tags
/// are the Display text the OverCap log prints).
fn refused(name: &'static str) -> std::io::Error {
    std::io::Error::other(name)
}

/// The next identity directory after `after`, in id order (an error names
/// a malformed tree). Upstream: `next` (learned_dirs.zig:14).
pub fn next(root: &str, keep: &str, after: Option<u64>) -> std::io::Result<Option<u64>> {
    let mut out: Option<u64> = None;
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(e),
        Err(_) => return Err(refused("LearnedDirectoryRead")),
    };
    for entry in entries {
        let entry = entry.map_err(|_| refused("LearnedDirectoryRead"))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.len() != 16 {
            continue;
        }
        let Some(id) = u64::from_str_radix(name, 16).ok() else {
            continue;
        };
        if id == u64::MAX {
            return Err(refused("LearnedDirectoryType"));
        }
        if !entry
            .file_type()
            .map_err(|_| refused("LearnedDirectoryRead"))?
            .is_dir()
        {
            return Err(refused("LearnedDirectoryType"));
        }
        if is_current(keep, id) || after.is_some_and(|a| id <= a) {
            continue;
        }
        if out.is_none_or(|o| id < o) {
            out = Some(id);
        }
    }
    Ok(out)
}

/// One file unlinked, a missing one fine. Upstream: `unlink`
/// (learned_dirs.zig:32) — a directory refuses.
pub fn unlink(file: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(file) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(refused("LearnedUnlink")),
    }
}

/// A state payload's key from its file name: 16 lowercase hex digits and
/// one of the three payload suffixes (`.bin`, `.r0.bin`, `.r1.bin`).
/// Upstream: `stateKey` (learned_dirs.zig:40).
fn state_key(name: &str) -> Option<u64> {
    let bytes = name.as_bytes();
    if bytes.len() < 16 {
        return None;
    }
    if !bytes[..16]
        .iter()
        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
    {
        return None;
    }
    let suffix = &name[16..];
    if suffix != ".bin" && suffix != ".r0.bin" && suffix != ".r1.bin" {
        return None;
    }
    u64::from_str_radix(&name[..16], 16).ok()
}

/// A temporary part file's name under the learned tree. Upstream:
/// `partName` (learned_dirs.zig:50).
fn part_name(name: &str) -> bool {
    if name == "index.part" || name == "pending.part" || name == "used.part" {
        return true;
    }
    name.strip_suffix(".part")
        .is_some_and(|stem| state_key(stem).is_some())
}

/// An identity directory's name: 16 lowercase hex digits. Upstream:
/// `identityName` (learned_dirs.zig:55).
fn identity_name(name: &str) -> bool {
    name.len() == 16
        && name
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// An identity's lock, an flock on its directory (no file): one server
/// learns, indexes or sweeps it; `None` when busy. Upstream:
/// `lockIdentity` (learned_dirs.zig:65).
pub fn lock_identity(dir: &str, wait: bool) -> std::io::Result<Option<Lease>> {
    match folder_lock::hold_writer(Path::new(dir), wait) {
        Ok(lease) => Ok(Some(lease)),
        Err(folder_lock::Error::Busy) => Ok(None),
        Err(_) => Err(refused("LearnedLock")),
    }
}

/// The open's wait for another server's learn: a learn is bounded disk
/// writes, so a writer held past this is wedged. Upstream: `open_wait_ms`
/// (learned_dirs.zig:69).
pub const OPEN_WAIT_MS: u64 = 600_000;

/// An identity's lock for an open, after any other server's learn,
/// `LearnedBusy` past `limit_ms`. Upstream: `lockForOpen`
/// (learned_dirs.zig:72).
pub fn lock_for_open(dir: &str, limit_ms: u64) -> std::io::Result<Lease> {
    if let Some(lease) = lock_identity(dir, false)? {
        return Ok(lease);
    }
    let mut waited: u64 = 0;
    while waited < limit_ms {
        std::thread::sleep(Duration::from_millis(50));
        waited += 50;
        if let Some(lease) = lock_identity(dir, false)? {
            return Ok(lease);
        }
    }
    Err(refused("LearnedBusy"))
}

/// Stale `.part` files go: `own` (its lock the caller's) and other
/// identities no live server holds; links never followed. Upstream:
/// `cleanupParts` (learned_dirs.zig:85).
pub fn cleanup_parts(root: &str, own: &str) -> std::io::Result<()> {
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return Err(refused("LearnedDirectoryRead")),
    };
    let own_name = Path::new(own)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    for entry in entries {
        let entry = entry.map_err(|_| refused("LearnedDirectoryRead"))?;
        let name = entry.file_name();
        let Some(name) = name.to_str().map(str::to_string) else {
            continue;
        };
        let kind = entry
            .file_type()
            .map_err(|_| refused("LearnedDirectoryRead"))?;
        if kind.is_file() && name == "clock.part" {
            match std::fs::remove_file(entry.path()) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => return Err(refused("LearnedUnlink")),
            }
            continue;
        }
        if !identity_name(&name) {
            continue;
        }
        if !kind.is_dir() {
            return Err(refused("LearnedDirectoryType"));
        }
        let sub_path = format!("{root}/{name}");
        let held = if own_name == name {
            None
        } else {
            match lock_identity(&sub_path, false)? {
                Some(lease) => Some(lease),
                None => continue,
            }
        };
        let result = (|| -> std::io::Result<()> {
            let sub = std::fs::read_dir(&sub_path).map_err(|_| refused("LearnedDirectoryRead"))?;
            for file in sub {
                let file = file.map_err(|_| refused("LearnedDirectoryRead"))?;
                let fname = file.file_name();
                let Some(fname) = fname.to_str() else {
                    continue;
                };
                if file
                    .file_type()
                    .map_err(|_| refused("LearnedDirectoryRead"))?
                    .is_file()
                    && part_name(fname)
                {
                    match std::fs::remove_file(file.path()) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(_) => return Err(refused("LearnedUnlink")),
                    }
                }
            }
            Ok(())
        })();
        if let Some(lease) = held {
            lease.release();
        }
        result?;
    }
    Ok(())
}

/// Payloads have no token metadata to recover a lost index entry; only
/// exact owned, unreferenced names go. Upstream: `removeUnindexed`
/// (learned_dirs.zig:116).
pub fn remove_unindexed(dir: &str, keys: &[u64]) -> std::io::Result<()> {
    let indexed: std::collections::HashSet<u64> = keys.iter().copied().collect();
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return Err(refused("LearnedDirectoryRead")),
    };
    for entry in entries {
        let entry = entry.map_err(|_| refused("LearnedDirectoryRead"))?;
        if !entry
            .file_type()
            .map_err(|_| refused("LearnedDirectoryRead"))?
            .is_file()
        {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(key) = state_key(name) else {
            continue;
        };
        if indexed.contains(&key) {
            continue;
        }
        match std::fs::remove_file(entry.path()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return Err(refused("LearnedUnlink")),
        }
    }
    Ok(())
}

/// The folder's lock file (Windows keeps the identity lock in one) goes
/// while this caller holds the lock; held: kept. Upstream:
/// `dropLockFile` (learned_dirs.zig:145).
pub fn drop_lock_file(dir: &str) {
    let file = Path::new(dir).join(folder_lock::LOCK_FILE);
    if std::fs::File::open(&file).is_err() {
        return;
    }
    let Ok(Some(lease)) = lock_identity(dir, false) else {
        return;
    };
    let _ = std::fs::remove_file(&file);
    lease.release();
}

/// The bytes of every regular file directly in `dir`. Upstream: `bytes`
/// (learned_dirs.zig:36) — anything else in the tree is a type error.
pub fn bytes(dir: &str) -> std::io::Result<u64> {
    let mut n: u64 = 0;
    // A missing directory holds nothing (upstream's `errno(-1) == .NOENT`
    // read after the failed opendir)
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(_) => return Err(refused("LearnedDirectoryRead")),
    };
    for entry in entries {
        let entry = entry.map_err(|_| refused("LearnedDirectoryRead"))?;
        let name = entry.file_name();
        if name == "." || name == ".." {
            continue;
        }
        let name_text = name.to_string_lossy();
        if folder_lock::is_lock_file(&name_text) {
            continue;
        }
        if !entry
            .file_type()
            .map_err(|_| refused("LearnedDirectoryRead"))?
            .is_file()
        {
            return Err(refused("LearnedDirectoryType"));
        }
        let len = entry
            .metadata()
            .map_err(|_| refused("LearnedDirectoryRead"))?
            .len();
        n = n.checked_add(len).ok_or_else(|| refused("Overflow"))?;
    }
    Ok(n)
}

/// One file's size, 0 when missing. Upstream: `fileBytes`
/// (learned_dirs.zig:52).
pub fn file_bytes(file: &Path) -> std::io::Result<u64> {
    match std::fs::metadata(file) {
        Ok(m) => Ok(m.len()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(_) => Err(refused("LearnedDirectoryRead")),
    }
}

/// Another identity's bytes (0 for the current one). Upstream:
/// `otherBytes` (learned_dirs.zig:60).
pub fn other_bytes(root: &str, keep: &str, id: u64) -> std::io::Result<u64> {
    if is_current(keep, id) {
        return Ok(0);
    }
    bytes(&path_of(root, id))
}

/// Every other identity's bytes, in id order. Upstream: `totalOthers`
/// (learned_dirs.zig:66).
pub fn total_others(root: &str, keep: &str) -> std::io::Result<u64> {
    let mut bad: Option<u64> = None;
    size_others(root, keep, &mut bad)
}

/// `total_others`, with the identity whose bytes could not be read in `bad`
/// (None: the root's listing failed). Upstream: `sizeOthers`
/// (learned_dirs.zig:178).
pub fn size_others(root: &str, keep: &str, bad: &mut Option<u64>) -> std::io::Result<u64> {
    let mut cursor: Option<u64> = None;
    let mut n: u64 = 0;
    loop {
        *bad = None;
        let Some(id) = next(root, keep, cursor)? else {
            return Ok(n);
        };
        *bad = Some(id);
        n = n
            .checked_add(other_bytes(root, keep, id)?)
            .ok_or_else(|| refused("Overflow"))?;
        cursor = Some(id);
    }
}

/// Every identity's bytes. Upstream: `total` (learned_dirs.zig:76).
pub fn total(root: &str) -> std::io::Result<u64> {
    total_others(root, "-")
}

/// An identity's recency hint: the word its open stamped. Upstream: `used`
/// (learned_dirs.zig:80) — a torn (short) read is the oldest, 0; an I/O
/// error refuses.
pub fn used(root: &str, id: u64) -> std::io::Result<u64> {
    let path = format!("{}/{id:016x}/used", root);
    let mut file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(_) => return Err(refused("LearnedDirectoryRead")),
    };
    let mut data = [0u8; 8];
    match file.read_exact(&mut data) {
        Ok(()) => Ok(u64::from_le_bytes(data)),
        // A torn recency hint is oldest; it cannot make a learned payload valid
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(0),
        Err(_) => Err(refused("LearnedDirectoryRead")),
    }
}

/// Another identity's tree removed, its files first. Upstream:
/// `removeOther` (learned_dirs.zig:90) — the acknowledged deletion.
pub fn remove_other(root: &str, keep: &str, id: u64) -> std::io::Result<()> {
    if is_current(keep, id) {
        return Ok(());
    }
    let dir = path_of(root, id);
    // The tree's health first: a refused type error, not a partial
    // delete; a missing tree is already gone (upstream's empty Ok)
    bytes(&dir)?;
    let held = match lock_identity(&dir, false)? {
        Some(lease) => lease,
        None => return Err(refused("LearnedBusy")),
    };
    {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(_) => return Err(refused("LearnedDirectoryRead")),
        };
        for entry in entries {
            let entry = entry.map_err(|_| refused("LearnedDirectoryRead"))?;
            let name = entry.file_name();
            if name == "." || name == ".." {
                continue;
            }
            if !entry
                .file_type()
                .map_err(|_| refused("LearnedDirectoryRead"))?
                .is_file()
            {
                return Err(refused("LearnedDirectoryType"));
            }
            unlink(&entry.path())?;
        }
    }
    held.release(); // before rmdir: on Windows the lock is a file inside the directory
    match std::fs::remove_dir(&dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(refused("LearnedUnlink")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's test (learned_dirs.zig:121): acknowledged deletion
    /// refuses a directory and accepts an absent file.
    #[test]
    fn acknowledged_deletion_refuses_a_directory_and_accepts_an_absent_file() {
        let dir = std::env::temp_dir().join(format!("tf-unlink-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        assert!(unlink(&dir).is_err());
        assert!(unlink(&dir.join("absent")).is_ok());
        std::fs::remove_dir(&dir).unwrap();
    }
}
