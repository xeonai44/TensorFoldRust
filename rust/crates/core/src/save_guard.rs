//! Unresolved whole-checkpoint saves refuse reopening until a complete retry
//! or verified rollback succeeds.
//!
//! Port of `zig/src/core/save_guard.zig` (43 lines).

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

/// The marker an unresolved save leaves in the model's folder.
///
/// Upstream: `save_guard.zig:3  pub const name`.
pub const NAME: &str = ".tensorfold-save-pending";

/// Why the guard refused.
///
/// Upstream: `save_guard.zig`'s error set.
#[derive(Debug)]
pub enum SaveGuardError {
    /// A save began and did not finish.
    CheckpointSaveUncertain,
    /// The folder or marker could not be read or written.
    Io(io::Error),
}

impl fmt::Display for SaveGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveGuardError::CheckpointSaveUncertain => {
                f.write_str("checkpoint save uncertain: retry the save or roll back the model")
            }
            SaveGuardError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SaveGuardError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SaveGuardError::Io(e) => Some(e),
            SaveGuardError::CheckpointSaveUncertain => None,
        }
    }
}

impl From<io::Error> for SaveGuardError {
    fn from(e: io::Error) -> SaveGuardError {
        SaveGuardError::Io(e)
    }
}

/// Refuses when a pending save's marker is in `dir`.
///
/// Upstream: `save_guard.zig:4  pub fn check`.
pub fn check(dir: &Path) -> Result<(), SaveGuardError> {
    match fs::symlink_metadata(dir.join(NAME)) {
        Ok(_) => Err(SaveGuardError::CheckpointSaveUncertain),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Leaves the marker, synced with its folder, before a whole-checkpoint save.
///
/// Upstream: `save_guard.zig:13  pub fn begin`.
pub fn begin(dir: &Path) -> Result<(), SaveGuardError> {
    let folder = File::open(dir)?;
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join(NAME))
    {
        Ok(mut marker) => {
            marker.write_all(
                b"Unresolved Living Weights save. Retry the same save or roll back the model.\n",
            )?;
            marker.sync_all()?;
            sync_dir(&folder)?;
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => sync_dir(&folder)?,
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Removes the marker once the save is complete and its folder synced.
///
/// Upstream: `save_guard.zig:24  pub fn finish`.
pub fn finish(dir: &Path) -> Result<(), SaveGuardError> {
    let folder = File::open(dir)?;
    sync_dir(&folder)?;
    match fs::remove_file(dir.join(NAME)) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    }
    if let Err(e) = sync_dir(&folder) {
        let _ = begin(dir);
        return Err(e.into());
    }
    Ok(())
}

/// Flushes a folder's entries; Windows cannot flush a folder via a file
/// handle (the marker itself is synced).
fn sync_dir(dir: &File) -> io::Result<()> {
    if cfg!(windows) {
        let _ = dir;
        return Ok(());
    }
    dir.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn folder() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "tensorfold-save-guard-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).expect("a temp folder");
        p
    }

    /// Upstream has no walk; this one pins the marker's life.
    #[test]
    fn the_marker_refuses_until_the_save_finishes() {
        let dir = folder();
        check(&dir).expect("no marker yet");
        begin(&dir).expect("begun");
        assert!(dir.join(NAME).exists());
        assert!(matches!(
            check(&dir),
            Err(SaveGuardError::CheckpointSaveUncertain)
        ));
        // A second begin over a pending marker is fine and keeps it.
        begin(&dir).expect("begun again");
        finish(&dir).expect("finished");
        assert!(!dir.join(NAME).exists());
        check(&dir).expect("cleared");
        // Finishing with no marker is a no-op.
        finish(&dir).expect("nothing to finish");
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
