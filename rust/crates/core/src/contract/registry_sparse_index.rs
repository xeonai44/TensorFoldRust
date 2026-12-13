//! `topk_rows.cu`'s, `sparse_index.cu`'s and `sparse_rows.cu`'s launches:
//! row top-k, indexer scores, summaries and lists.
//!
//! Port of `zig/src/core/contract/sparse_index_records.zig` (37 lines). The
//! tables are functions because Rust's `Default` is not const.

use super::limits::{SMS, Usage};
use super::registry_shared_attention::{CudaRecord, Override};
use crate::contract::limits::CudaLaunch;

/// Five SMs of one usage: registers per SM, one static and bound each.
fn with(regs: [u32; 5], static_: u32, bound: u32) -> [Usage; SMS.len()] {
    let mut out = [Usage {
        regs: 0,
        static_: 0,
        bound: 0,
        local: 0,
    }; SMS.len()];
    let mut i = 0;
    while i < SMS.len() {
        out[i] = Usage {
            regs: regs[i],
            static_,
            bound,
            local: 0,
        };
        i += 1;
    }
    out
}

/// nvcc 13.0, sm_80 / 86 / 89 / 120 / 121 (`--ftz=false`); the scores' shared
/// memory is 64 heads' at most.
///
/// Upstream: `sparse_index_records.zig:19  pub const cuda`.
pub fn cuda() -> [CudaRecord; 7] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "sparse index tf_index_scores (64 heads)",
                symbol: "tf_index_scores",
                image: "sparse_index",
                threads: 64,
                dynamic: 16640,
                ..CudaLaunch::default()
            },
            usage: with([40, 64, 48, 46, 46], 0, 64),
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "sparse index tf_index_blocks",
                symbol: "tf_index_blocks",
                image: "sparse_index",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: with([30, 34, 34, 26, 26], 16, 128),
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "sparse index tf_index_open_blocks",
                symbol: "tf_index_open_blocks",
                image: "sparse_index",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: with([25, 37, 37, 32, 32], 16, 128),
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "sparse rows tf_index_scores_rows (64 heads)",
                symbol: "tf_index_scores_rows",
                image: "sparse_rows",
                threads: 64,
                dynamic: 16384,
                ..CudaLaunch::default()
            },
            usage: with([86, 90, 90, 46, 46], 0, 64),
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "sparse rows tf_index_lists",
                symbol: "tf_index_lists",
                image: "sparse_rows",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: with([48, 48, 48, 40, 40], 0, 256),
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "topk rows tf_topk_rows",
                symbol: "tf_topk_rows",
                image: "topk_rows",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: with([56, 54, 54, 40, 40], 1064, 128),
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "topk rows tf_topk_rows_wide",
                symbol: "tf_topk_rows_wide",
                image: "topk_rows",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: with([32, 56, 56, 60, 64], 1288, 1024),
            ..CudaRecord::default()
        },
    ]
}

/// nvcc 13.2 where it differs.
///
/// Upstream: `sparse_index_records.zig:30  pub const nvcc132`.
pub fn nvcc132() -> [Override; 2] {
    [
        Override {
            name: "sparse index tf_index_scores (64 heads)",
            usage: with([40, 64, 48, 56, 56], 0, 64),
        },
        Override {
            name: "topk rows tf_topk_rows_wide",
            usage: with([32, 57, 57, 64, 64], 1288, 1024),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `sparse_index_records.zig:35  test "sparse index records:
    /// the launches fit every SM by their measured records"` - its
    /// `registry.checkCuda` is unported, so this pins the tables instead.
    #[test]
    fn the_sparse_index_records_are_whole() {
        let cuda = cuda();
        assert_eq!(cuda.len(), 7);
        assert!(cuda.iter().all(|r| r.launch.threads > 0));
        assert!(
            cuda.iter()
                .any(|r| r.launch.dynamic == 64 * 128 * 2 + 64 * 4)
        );
        let over = nvcc132();
        assert_eq!(over.len(), 2);
        for o in &over {
            let base = cuda
                .iter()
                .find(|r| r.launch.name == o.name)
                .expect("a base");
            assert_ne!(o.usage, base.usage);
        }
    }
}
