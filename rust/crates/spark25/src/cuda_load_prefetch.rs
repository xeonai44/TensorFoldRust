//! Read-only layer prefetch through core; uploads and page drops retain their
//! loader's order.
//!
//! Port of `zig/src/families/spark25/cuda_load_prefetch.zig` (8 lines):
//! `begin` over the core `checkpoint_read_ahead` module.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::checkpoint_read_ahead::{self, Scope};

/// A layer's pages read ahead, `count` readers over `model.layers.{i}.`.
///
/// Upstream: `cuda_load_prefetch.zig:4  pub fn begin`.
///
/// # Errors
/// The core read-ahead's bad-reader-count or thread-start refusal.
pub fn begin(ck: &Checkpoint, i: usize, count: usize) -> Result<Scope, checkpoint_read_ahead::Error> {
    if count == 0 {
        return Ok(Scope::default());
    }
    checkpoint_read_ahead::checkpoint(ck, &format!("model.layers.{i}."), count, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-spark25-load-prefetch-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Port-added: `count == 0` is a no-op and a layer prefetch reads only
    /// `model.layers.{i}.` tensors, not another layer's.
    #[test]
    fn begin_is_a_noop_at_zero_and_reads_only_the_named_layer() {
        let tmp = TempDir::new("begin");
        let a = vec![0xABu8; 64];
        let b = vec![0xCDu8; 32];
        let entries = [
            FixtureEntry {
                name: "model.layers.2.mlp.up_proj.weight",
                dtype: "U8",
                shape: &[64],
                bytes: &a,
            },
            FixtureEntry {
                name: "model.layers.3.mlp.up_proj.weight",
                dtype: "U8",
                shape: &[32],
                bytes: &b,
            },
        ];
        checkpoint_fixture::write(&tmp.0.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(&tmp.0).unwrap();
        let mut none = begin(&ck, 2, 0).unwrap();
        assert_eq!(none.check().unwrap(), 0);
        let mut reading = begin(&ck, 2, 1).unwrap();
        assert_eq!(reading.check().unwrap(), 64);
    }
}
