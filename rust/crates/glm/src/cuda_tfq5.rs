//! GLM TFQ5 (`pw_v5_tables.bin` + `moe_L{ll}.tffp5` + optional dense `.tffp5`) host detection.
//!
//! Port of the host-visible detection half of `zig/src/families/glm/cuda_tfq5.zig`
//! (lines 9-20) plus the `hasTables`/`hasDense` helpers it calls from
//! `zig/src/cuda/tfq5_moe.zig` (lines 58-77). `Store5`'s device buffers, row/column
//! TP uploads and MoE layer loader need the CUDA driver and are not part of this
//! host tranche.

use std::fs::File;
use std::path::Path;

/// The TFQ5 table sidecar's file name (`cuda_tfq5.zig:11`).
pub const TABLES_FILE: &str = "pw_v5_tables.bin";

/// Whether `dir/pw_v5_tables.bin` is present (upstream `cuda.tfq5.hasTables`,
/// `tfq5_moe.zig:58`: the file opens, contents unchecked).
#[must_use]
pub fn has_tables(dir: &Path) -> bool {
    File::open(dir.join(TABLES_FILE)).is_ok()
}

/// Whether `dir` has `pw_v5_tables.bin` and at least one regular non-MoE
/// `.tffp5` shard (upstream `cuda.tfq5.hasDense`, `tfq5_moe.zig:65`: symlinks
/// and `moe_L*` are skipped).
#[must_use]
pub fn has_dense(dir: &Path) -> bool {
    if !has_tables(dir) {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !kind.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".tffp5") || name.starts_with("moe_L") {
            continue;
        }
        return true;
    }
    false
}

/// Whether `dir` holds `pw_v5_tables.bin` and at least one `.tffp5` dense or
/// MoE shard (files and symlinks alike).
///
/// Upstream: `cuda_tfq5.zig:10  pub fn isTfq5`.
#[must_use]
pub fn is_tfq5(dir: &Path) -> bool {
    if !has_tables(dir) {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !kind.is_file() && !kind.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        if name.to_string_lossy().ends_with(".tffp5") {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-glm-tfq5-{tag}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Port-added: upstream has no `cuda_tfq5_test.zig`; pins the exact
    /// `isTfq5` gate (`cuda_tfq5.zig:10-20`) over synthetic files.
    #[test]
    fn is_tfq5_needs_the_tables_file_and_a_tffp5_file_or_symlink_in_the_folder() {
        let tmp = TempDir::new("detect");
        let dir = tmp.path();
        assert!(!is_tfq5(dir));
        assert!(!has_tables(dir));
        assert!(!has_dense(dir));

        fs::write(dir.join("moe_L03.tffp5"), b"synthetic shard").unwrap();
        assert!(!is_tfq5(dir));

        fs::write(dir.join(TABLES_FILE), b"synthetic table").unwrap();
        assert!(has_tables(dir));
        assert!(is_tfq5(dir));
        assert!(!has_dense(dir));

        fs::remove_file(dir.join("moe_L03.tffp5")).unwrap();
        assert!(!is_tfq5(dir));

        fs::write(dir.join("dense.tffp5"), b"synthetic dense").unwrap();
        assert!(is_tfq5(dir));
        assert!(has_dense(dir));

        fs::remove_file(dir.join("dense.tffp5")).unwrap();
        fs::create_dir(dir.join("ignored.tffp5")).unwrap();
        assert!(!is_tfq5(dir));
        assert!(!has_dense(dir));

        #[cfg(unix)]
        {
            let target = dir.join("real-shard");
            fs::write(&target, b"synthetic shard").unwrap();
            std::os::unix::fs::symlink("real-shard", dir.join("linked.tffp5")).unwrap();
            assert!(is_tfq5(dir));
            // hasDense admits regular files only (tfq5_moe.zig:72)
            assert!(!has_dense(dir));
            fs::remove_file(target).unwrap();
            assert!(is_tfq5(dir));
            fs::remove_file(dir.join("linked.tffp5")).unwrap();
            assert!(!is_tfq5(dir));
        }
    }

    /// Port-added: `hasDense` excludes every `moe_L*` shard and requires the
    /// tables file (`tfq5_moe.zig:65`).
    #[test]
    fn has_dense_takes_a_non_moe_tffp5_beside_the_tables_file() {
        let tmp = TempDir::new("dense");
        let dir = tmp.path();
        fs::write(dir.join("dense.tffp5"), b"dense").unwrap();
        assert!(!has_dense(dir));
        fs::write(dir.join(TABLES_FILE), b"tables").unwrap();
        assert!(has_dense(dir));
        fs::remove_file(dir.join("dense.tffp5")).unwrap();
        fs::write(dir.join("moe_L00.tffp5"), b"moe").unwrap();
        assert!(!has_dense(dir));
        assert!(is_tfq5(dir));
    }
}
