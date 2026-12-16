//! Paged Flash Next cache launches: measured nvcc 13.0 resources for all
//! five SM targets.
//!
//! Port of `zig/src/core/contract/flashnext_pages_pending.zig` (23 lines).
//! Upstream's walk also checks each symbol against `registry.cuda`, whose
//! union is unported, so the port pins the fit and usage checks.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_prep_paged",
            symbol: "fn_attn_prep_paged",
            image: "flashnext_attn",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_prep_media_paged",
            symbol: "fn_attn_prep_media_paged",
            image: "flashnext_attn",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_qsa_pool_paged",
            symbol: "fn_qsa_pool_paged",
            image: "flashnext_attn",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_qsa_pool_media_paged",
            symbol: "fn_qsa_pool_media_paged",
            image: "flashnext_attn",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_qsa_scores_paged",
            symbol: "fn_qsa_scores_paged",
            image: "flashnext_attn",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 215,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 218,
                static_: 16384,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_chunks_ahead_paged",
            symbol: "fn_attn_chunks_ahead_paged",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 77312,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 76,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 73,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 73,
                static_: 1280,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_chunks_one_paged",
            symbol: "fn_attn_chunks_one_paged",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 26624,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 72,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_fused_paged",
            symbol: "fn_attn_fused_paged",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 26624,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 118,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 123,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 123,
                static_: 896,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn flash_next_paged_launches_measured_resources_satisfy_every_sm_launch_limit() {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
        for u in r.usage {
            assert!(u.regs > 0);
            assert_eq!(r.launch.threads, u.bound);
        }
    }
}
