//! Load-only checkpoint pages leave Linux's cache after their last read;
//! runtime sources keep their own policy.
//!
//! Port of `zig/src/core/checkpoint_cache.zig` (138 lines). Upstream's
//! `anytype`/`comptime` parameters become the [`Closeable`] trait and `FnMut`
//! callbacks, and its `Io.Dir` paths become `std::path::Path` (the
//! NUL-terminated sentinel paths exist for Zig's C openings; `std::fs` takes
//! plain paths). The `keep` list's nested `file.file` handles are the held
//! `std::fs::File`s themselves, compared by inode.

use std::fs::File;
use std::path::{Path, PathBuf};

pub use crate::checkpoint_drop::{Load, range};

/// A checkpoint whose borrowed bytes are released and then closed.
///
/// Upstream: `checkpoint_cache.zig:8  pub fn close` (`anytype`).
pub trait Closeable {
    /// Let the borrowed bytes go.
    fn release(&mut self);
    /// Close the checkpoint after its bytes are released.
    fn close(&mut self);
}

/// Deferred in the checkpoint's owning load scope, after all users of its
/// borrowed bytes.
///
/// Upstream: `checkpoint_cache.zig:8  pub fn close`.
pub fn close<C: Closeable + ?Sized>(ck: &mut C) {
    ck.release();
    ck.close();
}

/// A completed positional read needs no mapping release. Advice is best
/// effort and never changes file bytes.
///
/// Upstream: `checkpoint_cache.zig:14  pub fn drop`.
pub fn drop_file(file: &File) {
    crate::checkpoint_drop::drop_file(file);
}

/// Only the pack's explicit load sources, including nested index paths; no
/// recursive directory sweep.
///
/// Upstream: `checkpoint_cache.zig:19  pub fn files`.
pub fn files(dir: &Path, names: &[&str]) {
    if !cfg!(target_os = "linux") {
        return;
    }
    visit(dir, names, drop_file);
}

/// Upstream: `checkpoint_cache.zig:24  fn visit`.
fn visit(dir: &Path, names: &[&str], mut advise: impl FnMut(&File)) {
    for name in names {
        let Ok(f) = File::open(dir.join(name)) else {
            continue;
        };
        advise(&f);
    }
}

/// Flash Next also closes shards while loading; its live PLE mappings must be
/// excluded from the final sweep.
///
/// Upstream: `checkpoint_cache.zig:35  pub fn shards`.
pub fn shards(paths: &[PathBuf], keep: &[&File]) {
    if !cfg!(target_os = "linux") {
        return;
    }
    walk(paths, keep, drop_file);
}

/// `paths` from the index (checkpoint's shard files), so shards nested under
/// tensors/ are reached; held inodes skipped.
///
/// Upstream: `checkpoint_cache.zig:41  fn walk`.
fn walk(paths: &[PathBuf], keep: &[&File], mut advise: impl FnMut(&File)) {
    'entries: for path in paths {
        let Ok(f) = File::open(path) else {
            continue;
        };
        let Ok(stat) = f.metadata() else {
            continue;
        };
        for k in keep {
            let Ok(held) = k.metadata() else {
                continue 'entries;
            };
            if inode(&held) == inode(&stat) {
                continue 'entries;
            }
        }
        advise(&f);
    }
}

/// A file's inode as the stat walk compares it.
#[cfg(unix)]
fn inode(md: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    md.ino()
}

/// A file's inode as the stat walk compares it.
#[cfg(windows)]
fn inode(md: &std::fs::Metadata) -> u64 {
    use std::os::windows::fs::MetadataExt;
    md.file_index().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        reads: usize,
        releases: usize,
        closed: bool,
    }

    impl Closeable for Fake {
        fn release(&mut self) {
            assert!(self.reads == 3 && !self.closed);
            self.releases += 1;
        }

        fn close(&mut self) {
            assert!(self.releases == 1 && !self.closed);
            self.closed = true;
        }
    }

    impl Fake {
        fn load(&mut self, fail: bool) -> Result<(), &'static str> {
            self.reads += 1; // backbone
            self.reads += 1; // output head
            self.reads += 1; // separate drafter
            let result = if fail { Err("CopyRefused") } else { Ok(()) };
            // upstream's `defer closeCheckpoint(f)`, on both paths
            close(self);
            result
        }
    }

    /// Upstream: `checkpoint_cache.zig:79  test "checkpoint cache: last read
    /// precedes release and close on success and refusal"`.
    #[test]
    fn last_read_precedes_release_and_close_on_success_and_refusal() {
        for fail in [false, true] {
            let mut f = Fake {
                reads: 0,
                releases: 0,
                closed: false,
            };
            let got = f.load(fail);
            if fail {
                assert_eq!(got, Err("CopyRefused"));
            } else {
                assert_eq!(got, Ok(()));
            }
            assert_eq!(f.releases, 1);
            assert!(f.closed);
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tf-cache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tensors")).unwrap();
        dir
    }

    fn read_head(file: &File, buf: &mut [u8]) -> usize {
        use std::io::Read;
        let mut r = file;
        r.read(buf).unwrap()
    }

    /// Upstream: `checkpoint_cache.zig:88  test "checkpoint cache: final sweep
    /// reaches the index's nested shards and excludes live PLE and aliases"`.
    #[test]
    fn final_sweep_reaches_the_indexs_nested_shards_and_excludes_live_ple_and_aliases() {
        let dir = scratch("walk");
        for name in [
            "tensors/model-1.safetensors",
            "tensors/model-2.safetensors",
            "tensors/ple.safetensors",
        ] {
            std::fs::write(dir.join(name), name).unwrap();
        }
        #[cfg(not(target_os = "windows"))]
        std::os::unix::fs::symlink("ple.safetensors", dir.join("tensors/alias.safetensors"))
            .unwrap();
        let ple = File::open(dir.join("tensors/ple.safetensors")).unwrap();
        let keep = [&ple];
        let root = std::fs::canonicalize(&dir).unwrap();
        let paths: Vec<PathBuf> = ["model-1", "model-2", "ple", "alias", "missing"]
            .iter()
            .map(|name| root.join(format!("tensors/{name}.safetensors")))
            .collect();
        let mut count = 0usize;
        walk(&paths, &keep, |f| {
            let mut buf = [0u8; 64];
            let n = read_head(f, &mut buf);
            assert!(buf[..n].starts_with(b"tensors/model-"));
            count += 1;
        });
        assert_eq!(count, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `checkpoint_cache.zig:118  test "checkpoint cache: pack sweep
    /// names nested shards and skips missing and unrelated sources"`.
    #[test]
    fn pack_sweep_names_nested_shards_and_skips_missing_and_unrelated_sources() {
        let dir = scratch("visit");
        for name in [
            "a.safetensors",
            "tensors/b.safetensors",
            "runtime.safetensors",
        ] {
            std::fs::write(dir.join(name), name).unwrap();
        }
        let path = std::fs::canonicalize(&dir).unwrap();
        let mut count = 0usize;
        visit(
            &path,
            &[
                "a.safetensors",
                "missing.safetensors",
                "tensors/b.safetensors",
            ],
            |f| {
                let mut buf = [0u8; 64];
                let n = read_head(f, &mut buf);
                assert!(buf[..n] == *b"a.safetensors" || buf[..n] == *b"tensors/b.safetensors");
                count += 1;
            },
        );
        assert_eq!(count, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
