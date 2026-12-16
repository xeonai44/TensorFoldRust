//! Hy4-flash compressed/paged sparse indexer CUDA launch limits across SM 80, 86, 89, 120, and 121 (nvcc 13.0).
//!
//! Port of `zig/src/core/contract/hy4_index_paged_records.zig` (33 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_rope_table",
            symbol: "tf_hy4_idx_rope_table",
            image: "hy4_index_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 21,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 21,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 21,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_pool_1cta",
            symbol: "tf_hy4_idx_pool_1cta",
            image: "hy4_index_paged",
            threads: 128,
            dynamic: 49152,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_pool_small",
            symbol: "tf_hy4_idx_pool_small",
            image: "hy4_index_paged",
            threads: 128,
            cluster: 4,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 4,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 35856,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 35856,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_pool_persist",
            symbol: "tf_hy4_idx_pool_persist",
            image: "hy4_index_paged",
            threads: 256,
            dynamic: 49408,
            cluster: 4,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 4,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_q_mrope",
            symbol: "tf_hy4_idx_q_mrope",
            image: "hy4_index_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 29,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_score_decode",
            symbol: "tf_hy4_idx_score_decode",
            image: "hy4_index_paged",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 104,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_score_decode_rope",
            symbol: "tf_hy4_idx_score_decode_rope",
            image: "hy4_index_paged",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 111,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 120,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 120,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_score_prefill",
            symbol: "tf_hy4_idx_score_prefill",
            image: "hy4_index_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_select_1cta",
            symbol: "tf_hy4_idx_select_1cta",
            image: "hy4_index_paged",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_select_scan",
            symbol: "tf_hy4_idx_select_scan",
            image: "hy4_index_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 47,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 1040,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_select_merge",
            symbol: "tf_hy4_idx_select_merge",
            image: "hy4_index_paged",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 56,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 36112,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_pool_1cta_paged",
            symbol: "tf_hy4_idx_pool_1cta_paged",
            image: "hy4_index_paged",
            threads: 128,
            dynamic: 49152,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_pool_small_paged",
            symbol: "tf_hy4_idx_pool_small_paged",
            image: "hy4_index_paged",
            threads: 128,
            cluster: 4,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 4,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 35856,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 35856,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_pool_persist_paged",
            symbol: "tf_hy4_idx_pool_persist_paged",
            image: "hy4_index_paged",
            threads: 256,
            dynamic: 49408,
            cluster: 4,
            opt_in: true,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 4,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 4,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_score_decode_paged",
            symbol: "tf_hy4_idx_score_decode_paged",
            image: "hy4_index_paged",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 110,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 110,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 110,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 117,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 117,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_score_decode_rope_paged",
            symbol: "tf_hy4_idx_score_decode_rope_paged",
            image: "hy4_index_paged",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 112,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 112,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 112,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 123,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 123,
                static_: 32816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_index_paged tf_hy4_idx_score_prefill_paged",
            symbol: "tf_hy4_idx_score_prefill_paged",
            image: "hy4_index_paged",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 79,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32864,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn hy4_paged_indexer_cuda_every_launch_is_in_the_live_registry_and_fits_every_sm() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
