//! An exclusively owned compatibility/rank directory; disposable boots purge
//! it before tier workers start.
//!
//! Port of `zig/src/sessions/disk_namespace.zig` (29 lines). `Io.Dir` is
//! `std::fs` on Unix and the advisory lock is libc's `flock`; the locked
//! descriptor is kept by the returned namespace.

use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

/// The tier holds prompt tokens and their state: its folders are the owner's
/// alone.
///
/// Upstream: `disk_namespace.zig:8  pub const private`.
pub const PRIVATE_MODE: u32 = 0o700;

/// Why a namespace could not be prepared.
///
/// Upstream: `disk_namespace.zig:10  prepare`'s error set.
#[derive(Debug)]
pub enum Error {
    SessionNamespaceBusy,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::SessionNamespaceBusy => f.write_str("SessionNamespaceBusy"),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::SessionNamespaceBusy => None,
            Error::Io(e) => Some(e),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

/// The locked directory: the descriptor holds the advisory lock until it
/// drops.
///
/// Upstream: `Disk.close` releasing `disk_namespace.zig:12`'s lock.
#[derive(Debug)]
pub struct Namespace {
    dir: File,
    path: PathBuf,
}

impl Namespace {
    /// Takes the directory's exclusive non-blocking lock, makes it
    /// owner-only and discards its session files (`fresh`: all of them, else
    /// only the `.tmp` ones).
    ///
    /// Upstream: `disk_namespace.zig:10  pub fn prepare`.
    ///
    /// # Errors
    /// Another owner holds the lock, or the directory would not open, read
    /// or clean.
    pub fn prepare(path: &Path, fresh: bool) -> Result<Namespace, Error> {
        let dir = File::open(path)?;
        let fd = dir.as_raw_fd();
        // SAFETY: `fd` is an open directory descriptor; the non-blocking
        // exclusive lock only reads its identity.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(Error::SessionNamespaceBusy);
        }
        // A folder an earlier version made may be readable by others; this
        // one is ours alone. Best effort, as upstream.
        // SAFETY: the same open descriptor; the mode change touches only it.
        let _ = unsafe { libc::fchmod(fd, PRIVATE_MODE as libc::mode_t) };
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            if fresh || entry.file_name().to_string_lossy().ends_with(".tmp") {
                discard(path, &entry)?;
            }
        }
        Ok(Namespace {
            dir,
            path: path.to_path_buf(),
        })
    }

    /// The locked descriptor, which keeps the namespace alive.
    pub fn handle(&self) -> &File {
        &self.dir
    }

    /// The directory's path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Removes a `.tfs` or `.tmp` regular file; anything else is left alone.
///
/// Upstream: `disk_namespace.zig:21  pub fn discard`.
///
/// # Errors
/// The entry's kind would not read, or the file would not delete.
pub fn discard(dir: &Path, entry: &std::fs::DirEntry) -> Result<(), Error> {
    let name = entry.file_name();
    let name = name.to_string_lossy();
    if !name.ends_with(".tfs") && !name.ends_with(".tmp") {
        return Ok(());
    }
    // Not following symlinks, as upstream's statFile option.
    let kind = entry.file_type()?;
    if kind.is_file() {
        std::fs::remove_file(dir.join(entry.file_name()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn touch(dir: &Path, name: &str) {
        let mut file = File::create(dir.join(name)).expect("a file");
        file.write_all(b"x").expect("written");
    }

    /// Upstream has no walk; this one pins the lock, the fresh cleanup, the
    /// owner-only mode and the names left alone.
    #[test]
    fn prepare_locks_cleans_and_keeps_other_names() {
        let dir = std::env::temp_dir().join(format!("tensorfold-ns-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).expect("a dir");
        touch(&dir, "a.tfs");
        touch(&dir, "b.tmp");
        touch(&dir, "c.txt");

        let ns = Namespace::prepare(&dir, false).expect("a namespace");
        assert!(ns.handle().metadata().is_ok());
        assert_eq!(ns.path(), dir);
        assert!(dir.join("a.tfs").exists());
        assert!(!dir.join("b.tmp").exists());
        assert!(dir.join("c.txt").exists());
        assert!(matches!(
            Namespace::prepare(&dir, false),
            Err(Error::SessionNamespaceBusy)
        ));
        let mode = std::fs::metadata(&dir).expect("metadata").permissions();
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(mode.mode() & 0o777, PRIVATE_MODE);

        drop(ns);
        let ns = Namespace::prepare(&dir, true).expect("a fresh namespace");
        assert!(!dir.join("a.tfs").exists());
        assert!(dir.join("c.txt").exists());
        drop(ns);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    /// Mirrors upstream `disk_test.zig:319` "unknown dtype uses nonfollowing
    /// stat and cleanup errors surface": `discard` deletes `.tfs`/`.tmp`
    /// regular files without following links, leaves directories, symlinks
    /// and other names alone, and rejects a missing `.tmp` name (the port
    /// reads the kind through `DirEntry::file_type`, a non-following stat;
    /// upstream's synthetic `kind = .file` directory-delete error has no
    /// equivalent because Rust never overrides a directory's real kind).
    #[test]
    fn discard_skips_directories_symlinks_and_surfaces_missing_entries() {
        let dir = std::env::temp_dir().join(format!("tensorfold-ns-discard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).expect("a dir");
        touch(&dir, "old.tfs");
        std::fs::create_dir(dir.join("keep.tmp")).expect("keep dir");
        std::os::unix::fs::symlink("elsewhere", dir.join("link.tfs")).expect("link");
        touch(&dir, "missing.tmp");
        touch(&dir, "other.txt");

        let entry = |name: &str| -> std::fs::DirEntry {
            std::fs::read_dir(&dir)
                .expect("read dir")
                .map(|e| e.expect("entry"))
                .find(|e| e.file_name().to_string_lossy() == name)
                .unwrap_or_else(|| panic!("missing entry {name}"))
        };

        discard(&dir, &entry("old.tfs")).expect("delete regular tfs");
        assert!(!dir.join("old.tfs").exists());

        discard(&dir, &entry("keep.tmp")).expect("directory skipped");
        assert!(dir.join("keep.tmp").is_dir());

        discard(&dir, &entry("link.tfs")).expect("symlink skipped");
        assert!(std::fs::symlink_metadata(dir.join("link.tfs"))
            .expect("link metadata")
            .file_type()
            .is_symlink());

        discard(&dir, &entry("other.txt")).expect("other names skipped");
        assert!(dir.join("other.txt").exists());

        let missing = entry("missing.tmp");
        std::fs::remove_file(dir.join("missing.tmp")).expect("remove backing file");
        assert!(matches!(discard(&dir, &missing), Err(Error::Io(_))));

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
