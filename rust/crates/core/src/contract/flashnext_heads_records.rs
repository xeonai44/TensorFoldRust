//! Flash Next's DeltaNet twins on one rank's 8 key and 24 value heads, nvcc 13.0's usage from every SM's image.
//!
//! Port of `zig/src/core/contract/flashnext_heads_records.zig` (65 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_front_h8",
            symbol: "fn_gdn_front_h8",
            image: "flashnext_batch",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_norm_h8",
            symbol: "fn_gdn_norm_h8",
            image: "flashnext_batch",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 528,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_rows_h8",
            symbol: "fn_gdn_rows_h8",
            image: "flashnext_batch",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_rows_to_h8",
            symbol: "fn_gdn_rows_to_h8",
            image: "flashnext_batch",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_chain_tpr_h8",
            symbol: "fn_gdn_chain_tpr_h8",
            image: "flashnext_batch",
            threads: 256,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 129,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 129,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 129,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_fused_h8",
            symbol: "fn_gdn_fused_h8",
            image: "flashnext_batch",
            threads: 384,
            dynamic: 82496,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn flash_next_deltanet_twins_measured_on_every_sm_within_its_limits_launched_as_their_full_originals_are()
 {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
