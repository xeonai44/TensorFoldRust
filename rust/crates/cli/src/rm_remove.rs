//! Taking a planned removal out of a repo's cache folder: a link's own entry
//! goes, never what it points to.
//!
//! Port of `zig/src/cli/rm_remove.zig` (89 lines).

use crate::rm_plan::Plan;
use std::path::Path;

/// Removes `p` from the folder `name` in the cache at `root`: refs, the
/// snapshots' links, then blobs; true if it went.
///
/// Upstream: `rm_remove.zig:9  pub fn apply`.
///
/// # Errors
/// Filesystem errors below the cache folder.
pub fn apply(root: &Path, name: &str, p: &Plan) -> std::io::Result<bool> {
    let cache = root;
    let folder = cache.join(name);
    if p.whole {
        for sub in ["refs", "snapshots", "blobs"] {
            remove_tree(&folder.join(sub))?;
        }
    } else {
        for r in &p.refs {
            remove_below(&folder, &format!("refs/{r}"))?;
        }
        for s in &p.snapshots {
            remove_in(&folder, "snapshots", &s.name)?;
        }
        for b in &p.blobs {
            remove_below(&folder, &format!("blobs/{b}"))?;
        }
        for s in &p.snapshots {
            remove_in(&folder, ".no_exist", &s.name)?; // missing-file notes
        }
        for sub in ["refs", "snapshots", "blobs", ".no_exist"] {
            let _ = prune(&folder, sub)?;
        }
    }
    if !p.whole {
        return prune(cache, name);
    }
    remove_tree(&folder)?;
    Ok(true)
}

/// Removes `path` and everything in it: anything but a real folder is
/// unlinked, and only those are entered.
fn remove_tree(path: &Path) -> std::io::Result<()> {
    let st = match std::fs::symlink_metadata(path) {
        Ok(st) => st,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if !st.file_type().is_dir() {
        return unlink(path);
    }
    let mut names = Vec::new();
    for entry in std::fs::read_dir(path)? {
        names.push(entry?.file_name());
    }
    for n in names {
        remove_tree(&path.join(n))?;
    }
    std::fs::remove_dir(path)
}

/// Removes one entry that is not a folder.
fn unlink(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::IsADirectory => std::fs::remove_dir(path),
        Err(e) => Err(e),
    }
}

/// Removes the file at `rel` ('/'-joined) below `dir`, entering folders
/// without following links; emptied ones go.
fn remove_below(dir: &Path, rel: &str) -> std::io::Result<()> {
    let Some((first, rest)) = rel.split_once('/') else {
        return unlink(&dir.join(rel));
    };
    let sub = dir.join(first);
    match std::fs::symlink_metadata(&sub) {
        Ok(st) if st.file_type().is_dir() => {
            remove_below(&sub, rest)?;
        }
        Ok(_) => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    }
    let _ = prune(dir, first)?;
    Ok(())
}

/// Removes `name` and everything in it from the folder `sub` below `dir`,
/// when that folder exists.
fn remove_in(dir: &Path, sub: &str, name: &str) -> std::io::Result<()> {
    let d = dir.join(sub);
    match std::fs::symlink_metadata(&d) {
        Ok(st) if st.file_type().is_dir() => {}
        Ok(_) => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    }
    remove_tree(&d.join(name))
}

/// Removes the folder `name` below `dir` when nothing is in it; true when it
/// is gone.
fn prune(dir: &Path, name: &str) -> std::io::Result<bool> {
    match std::fs::remove_dir(dir.join(name)) {
        Ok(()) => Ok(true),
        Err(e) if is_not_empty(&e) => Ok(false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(e) => Err(e),
    }
}

fn is_not_empty(e: &std::io::Error) -> bool {
    // ENOTEMPTY is 66 on macOS and 39 on Linux; Rust's DirectoryNotEmpty
    // covers platforms that expose it.
    e.kind() == std::io::ErrorKind::DirectoryNotEmpty
        || matches!(e.raw_os_error(), Some(39) | Some(66))
}
