//! Host-safe directory creation that follows symlinked cache and parent
//! directories and refuses non-directories.
//!
//! Port of `zig/src/cli/hub.zig:317  pub fn ensureDirPath` (and its `:490`
//! security walk). The Zig helper backs `pull.zig`'s cache folder setup,
//! snapshot-link parents and EXLR8/TFQ5 staging directories; the Rust pull
//! driver is concurrently reserved (not wired to this seam yet), so this
//! module carries the standalone host function and its mirrored walk.

use std::fmt;
use std::path::Path;

/// What [`ensure_dir_path`] refused.
///
/// Upstream: the `error{NotDir, BadPathName}` set of `hub.zig:317`.
#[derive(Debug)]
pub enum DirError {
    /// A path component exists as a file (or a dangling symlink) rather than
    /// a directory (`error.NotDir`).
    NotDir,
    /// The path was empty (`error.BadPathName`).
    BadPathName,
    /// Any other filesystem error from the underlying `mkdir`/`lstat`.
    Io(std::io::Error),
}

impl fmt::Display for DirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirError::NotDir => f.write_str("NotDir"),
            DirError::BadPathName => f.write_str("BadPathName"),
            DirError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DirError {}

/// Ensures `path` and its parents exist, following symlinks to existing
/// directories instead of failing with NotDir.
///
/// Upstream: `zig/src/cli/hub.zig:317  pub fn ensureDirPath`.
///
/// # Errors
/// [`DirError::BadPathName`] for an empty path, [`DirError::NotDir`] when a
/// component is a regular file, a symlink to a file or a dangling symlink,
/// and [`DirError::Io`] for any other filesystem failure.
pub fn ensure_dir_path(path: &Path) -> Result<(), DirError> {
    if path.as_os_str().is_empty() {
        return Err(DirError::BadPathName);
    }
    if path.is_dir() {
        return Ok(());
    }
    // An existing non-directory includes dangling symlinks: Zig's openDir
    // returns FileNotFound for those after createDir raises EEXIST, and its
    // createDir PathAlreadyExists/openDir branch maps them to NotDir.
    if std::fs::symlink_metadata(path).is_ok() {
        return Err(DirError::NotDir);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && parent != path {
            ensure_dir_path(parent)?;
        }
    }
    match std::fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if path.is_dir() {
                Ok(())
            } else {
                Err(DirError::NotDir)
            }
        }
        Err(e) => Err(DirError::Io(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(tag: &str) -> TempRoot {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-hub-dirs-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            TempRoot(path)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Upstream: `hub.zig:490  test "security: ensureDirPath follows symlinked
    /// cache and parent directories and rejects non-directories"`.
    #[test]
    fn security_ensure_dir_path_follows_symlinked_cache_and_parent_directories_and_rejects_non_directories()
     {
        let tmp = TempRoot::new("walk");
        let base = &tmp.0;
        let blocked_file = base.join("regular_file");
        std::fs::write(&blocked_file, b"x").unwrap();
        assert!(matches!(
            ensure_dir_path(&blocked_file),
            Err(DirError::NotDir)
        ));
        assert!(matches!(
            ensure_dir_path(&blocked_file.join("sub")),
            Err(DirError::NotDir)
        ));
        assert!(matches!(
            ensure_dir_path(Path::new("")),
            Err(DirError::BadPathName)
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            std::fs::create_dir_all(base.join("real_hub")).unwrap();
            symlink("real_hub", base.join("link_hub")).unwrap();
            ensure_dir_path(&base.join("link_hub")).unwrap();
            let trailing = PathBuf::from(format!("{}/", base.join("link_hub").display()));
            ensure_dir_path(&trailing).unwrap();

            std::fs::create_dir_all(base.join("real_parent")).unwrap();
            symlink("real_parent", base.join("link_parent")).unwrap();
            ensure_dir_path(&base.join("link_parent/huggingface/hub")).unwrap();
            assert!(base.join("real_parent/huggingface/hub").is_dir());

            symlink("regular_file", base.join("link_to_file")).unwrap();
            assert!(matches!(
                ensure_dir_path(&base.join("link_to_file")),
                Err(DirError::NotDir)
            ));

            symlink("missing_target", base.join("dangling_link")).unwrap();
            assert!(matches!(
                ensure_dir_path(&base.join("dangling_link")),
                Err(DirError::NotDir)
            ));
            assert!(matches!(
                ensure_dir_path(&base.join("dangling_link/sub")),
                Err(DirError::NotDir)
            ));
        }
    }
}
