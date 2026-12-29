//! Read-only layer prefetch through core; uploads and page drops retain their loader's order.
//!
//! Port of `zig/src/families/glm/cuda_load_prefetch.zig` (21 lines): `Cut`
//! (:6), `begin` (:9) and `ranges` (:18). The read-ahead and `keptRanges`
//! helpers are the ported core `checkpoint_read_ahead` and
//! `exl3_load::kept_ranges` modules.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::checkpoint_prefetch::NotKept;
use tensorfold_core::checkpoint_read_ahead::{self, Keep, Scope};
use tensorfold_core::exl3_load;
use tensorfold_safetensors::Entry;

/// The rank's cut of a layer's routed experts, in intermediate elements: cuda_shard.Span's pair without its import.
///
/// Upstream: `cuda_load_prefetch.zig:6  pub const Cut`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub lo: usize,
    pub hi: usize,
}

/// The rank's cut, in core's terms: every other name stays whole, so other GLM checkpoints prefetch as they did.
///
/// Upstream: `cuda_load_prefetch.zig:18  fn ranges`.
struct CutKeep {
    cut: Cut,
}

impl Keep for CutKeep {
    fn ranges(
        &self,
        name: &str,
        entry: &Entry,
        at: u64,
        out: &mut Vec<[u64; 2]>,
    ) -> Result<(), NotKept> {
        exl3_load::kept_ranges(self.cut.lo, self.cut.hi, name, entry, at, out).map_err(|_| NotKept)
    }
}

/// A layer's pages read ahead, `count` threads over the byte ranges its EXL3 loader will take out of `cut`.
///
/// Upstream: `cuda_load_prefetch.zig:9  pub fn begin`.
///
/// # Errors
/// The core read-ahead's bad-reader-count or thread-start refusal.
pub fn begin(
    ck: &Checkpoint,
    prefix: &str,
    i: usize,
    count: usize,
    cut: Cut,
) -> Result<Scope, checkpoint_read_ahead::Error> {
    if count == 0 {
        return Ok(Scope::default());
    }
    let keep = CutKeep { cut };
    checkpoint_read_ahead::checkpoint(ck, &format!("{prefix}layers.{i}."), count, Some(&keep))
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
                "tf-glm-load-prefetch-{tag}-{}-{n}",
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

    /// Port-added: `count == 0` is a no-op, and a layer's prefetch reads only
    /// the EXL3 down-trellis cut and down-suh half from `exl3_load::kept_ranges`.
    #[test]
    fn begin_is_a_noop_at_zero_and_reads_only_the_exl3_kept_ranges() {
        let tmp = TempDir::new("begin");
        let trellis = vec![0xABu8; 2 * 2 * 32 * 2];
        let suh = vec![0xCDu8; 32 * 2];
        let entries = [
            FixtureEntry {
                name: "layers.2.mlp.experts.0.down_proj.trellis",
                dtype: "I16",
                shape: &[2, 2, 32],
                bytes: &trellis,
            },
            FixtureEntry {
                name: "layers.2.mlp.experts.0.down_proj.suh",
                dtype: "F16",
                shape: &[32],
                bytes: &suh,
            },
            FixtureEntry {
                name: "layers.3.mlp.experts.0.down_proj.trellis",
                dtype: "I16",
                shape: &[2, 2, 32],
                bytes: &trellis,
            },
        ];
        checkpoint_fixture::write(&tmp.0.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(&tmp.0).unwrap();
        let mut none = begin(&ck, "", 2, 0, Cut { lo: 0, hi: 16 }).unwrap();
        assert_eq!(none.check().unwrap(), 0);
        let cut = Cut { lo: 0, hi: 16 };
        let mut reading = begin(&ck, "", 2, 1, cut).unwrap();
        // down trellis: one 16-row tile of 2 columns x 64 bytes = 128 bytes;
        // down suh: 16 of 32 fp16 scales = 32 bytes
        assert_eq!(reading.check().unwrap(), 128 + 32);
        assert_eq!(trellis.len(), 2 * 2 * 32 * 2);
        assert_eq!(suh.len(), 32 * 2);
    }
}
