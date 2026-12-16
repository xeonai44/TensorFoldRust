//! Hy4-flash fused iHC (`hy4_ihc_fused`) and HC (`hy4_hc`) CUDA launch records from `nvcc 13.0` across 5 SMs.
//!
//! Port of `zig/src/core/contract/hy4_ihc_hc_records.zig` (44 lines). `sameS`'s
//! per-SM usage tuples are expanded in place; upstream's walk also checks each
//! launch against `registry.all_cuda`, whose union is unported, so the port
//! pins the fit check.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_hc hy4_hc_pre",
            symbol: "hy4_hc_pre",
            image: "hy4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 304,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 304,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 304,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 304,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 304,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_hc hy4_hc_head",
            symbol: "hy4_hc_head",
            image: "hy4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 47,
                static_: 176,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 176,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 176,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 176,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 176,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_hc hy4_hc_merge",
            symbol: "hy4_hc_merge",
            image: "hy4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_fused_boundary",
            symbol: "hy4_ihc_fused_boundary",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 46672,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 147,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 149,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 149,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_entry",
            symbol: "hy4_ihc_entry",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 46672,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 144,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_epilogue_head",
            symbol: "hy4_ihc_epilogue_head",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 34624,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 150,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 148,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 148,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 160,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_head_only",
            symbol: "hy4_ihc_head_only",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 34624,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 148,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 148,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 148,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_post_only",
            symbol: "hy4_ihc_post_only",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 7696,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 144,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_fused_boundary_coop",
            symbol: "hy4_ihc_fused_boundary_coop",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 138,
                static_: 46336,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 140,
                static_: 46336,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 140,
                static_: 46336,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 46336,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 46336,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_entry_coop",
            symbol: "hy4_ihc_entry_coop",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 139,
                static_: 45952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 141,
                static_: 45952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 141,
                static_: 45952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 153,
                static_: 45952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 153,
                static_: 45952,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_epilogue_head_coop",
            symbol: "hy4_ihc_epilogue_head_coop",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 102,
                static_: 42240,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 42240,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 42240,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 117,
                static_: 42240,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 117,
                static_: 42240,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_head_only_coop",
            symbol: "hy4_ihc_head_only_coop",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 107,
                static_: 41856,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 41856,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 41856,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 41856,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 41856,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_post_vec",
            symbol: "hy4_ihc_post_vec",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 12320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 12320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 12320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 12320,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 12320,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_pre_tiled_rb2",
            symbol: "hy4_ihc_pre_tiled_rb2",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 7080,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_pre_tiled_rb4",
            symbol: "hy4_ihc_pre_tiled_rb4",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 13904,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_head_tiled",
            symbol: "hy4_ihc_head_tiled",
            image: "hy4_ihc_fused",
            threads: 256,
            dynamic: 27552,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 61,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_fused_prefill_m8",
            symbol: "hy4_ihc_fused_prefill_m8",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 38,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "hy4_ihc_fused hy4_ihc_fused_prefill_m4",
            symbol: "hy4_ihc_fused_prefill_m4",
            image: "hy4_ihc_fused",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 38,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 18816,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn hy4_fused_ihc_and_hc_cuda_every_launch_fits_every_sm() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
