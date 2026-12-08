//! Complete single-device CUDA storage for the split Qwen4 TFP6 checkpoint.
//!
//! Port of `zig/src/families/qwen4/cuda_tfq6_pack.zig` (147 lines) — the
//! host half: the directory's TFP6 marker and the shard names. The
//! `Pack(C)` device struct (the shard inspection, the mapped payload and the
//! routed/shared MoeLayers) rides the CUDA device tranche with the TFQ6
//! modules it binds.

use std::path::Path;

/// Whether the directory holds a numbered TFP6 shard: a name starting
/// `moe_L` and ending `.tffp6` (upstream cuda_tfq6_pack.zig:6 marked).
pub fn marked(path: &Path) -> bool {
    let Ok(dir) = std::fs::read_dir(path) else {
        return false;
    };
    for entry in dir.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with("moe_L") && name.ends_with(".tffp6") {
            return true;
        }
    }
    false
}

/// The layer shard's name (upstream cuda_tfq6_pack.zig:16 shardName).
pub fn shard_name(layer: usize) -> String {
    format!("moe_L{layer:02}.tffp6")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch directory that removes itself.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let p = std::env::temp_dir().join(format!(
                "tf-tfq6-{}-{}-{tag}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn tfp6_intent_cannot_fall_back_when_the_first_numbered_sidecar_is_absent() {
        // upstream cuda_tfq6_pack.zig:135's test
        let tmp = TempDir::new("marked");
        assert!(!marked(tmp.path()));
        std::fs::write(tmp.path().join("moe_L00.tffp5"), "").unwrap();
        assert!(!marked(tmp.path()));
        std::fs::write(tmp.path().join("moe_L01.tffp6"), "").unwrap();
        assert!(marked(tmp.path()));
        // the shard names are the numbered TFP6 form
        assert_eq!(shard_name(0), "moe_L00.tffp6");
        assert_eq!(shard_name(41), "moe_L41.tffp6");
    }
}
