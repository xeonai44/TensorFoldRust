//! MiniMax-M3.1-Flash's CUDA kernels: every SM's compile records (nvcc 13.0, 13.2, 13.3).
//!
//! Port of `zig/src/core/contract/minimax_cuda_records.zig` (46 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_embed",
            symbol: "tf_mm3_embed",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_norm",
            symbol: "tf_mm3_norm",
            image: "minimax_m3",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_add_norm",
            symbol: "tf_mm3_add_norm",
            image: "minimax_m3",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 128,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_prep",
            symbol: "tf_mm3_prep",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 42,
                static_: 4096,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 4096,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 4096,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 4096,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 4096,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3_attn tf_mm3_index_scores_tc",
            symbol: "tf_mm3_index_scores_tc",
            image: "minimax_m3_attn",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 76,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 74,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 74,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 75,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 75,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3_attn tf_mm3_index_select",
            symbol: "tf_mm3_index_select",
            image: "minimax_m3_attn",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3_attn tf_mm3_attn_prompt_tc",
            symbol: "tf_mm3_attn_prompt_tc",
            image: "minimax_m3_attn",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 176,
                static_: 35840,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 176,
                static_: 35840,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 176,
                static_: 35840,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 165,
                static_: 35840,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 165,
                static_: 35840,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_swiglu_oai",
            symbol: "tf_mm3_swiglu_oai",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_router",
            symbol: "tf_mm3_router",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 31,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 37,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 37,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_route",
            symbol: "tf_mm3_route",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_moe_partial",
            symbol: "tf_mm3_moe_partial",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_top1",
            symbol: "tf_mm3_top1",
            image: "minimax_m3",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 14,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_put_words",
            symbol: "tf_mm3_put_words",
            image: "minimax_m3",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_tap",
            symbol: "tf_mm3_tap",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_markov",
            symbol: "tf_mm3_markov",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_vit_rope",
            symbol: "tf_mm3_vit_rope",
            image: "minimax_m3",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_splice",
            symbol: "tf_mm3_splice",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_top1f",
            symbol: "tf_mm3_top1f",
            image: "minimax_m3",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 12,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 13,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 13,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_pick_merge",
            symbol: "tf_mm3_pick_merge",
            image: "minimax_m3",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "minimax_m3 tf_mm3_patch_embed",
            symbol: "tf_mm3_patch_embed",
            image: "minimax_m3",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 8320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 8320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 8320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 8320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 8320,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn minimax_cuda_measured_launches_fit_their_physical_resource_limits() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
