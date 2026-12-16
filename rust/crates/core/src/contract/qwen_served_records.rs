//! The Qwen CUDA engine's MoE, plan and MTP launches, read by kernel-contract-limits from every SM's image.
//!
//! Port of `zig/src/core/contract/qwen_served_records.zig` (36 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_moe_router",
            symbol: "tf_moe_router",
            image: "moe",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 16512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16512,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_moe_router_tiles",
            symbol: "tf_moe_router_tiles",
            image: "moe",
            threads: 256,
            dynamic: 40960,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 182,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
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
            name: "tf_moe_topk",
            symbol: "tf_moe_topk",
            image: "moe",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 35,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_moe_combine",
            symbol: "tf_moe_combine",
            image: "moe",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts tf_plan_kernel_wm",
            symbol: "tf_plan_kernel_wm",
            image: "experts",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts tf_plan_rows_wm",
            symbol: "tf_plan_rows_wm",
            image: "experts",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts plan_rows",
            symbol: "_ZN10tf_experts9plan_rowsEPKiiiiPiS2_S2_S1_i",
            image: "experts",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 12672,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts plan_rank_rows",
            symbol: "_ZN10tf_experts14plan_rank_rowsEPKiiiPiS2_S1_i",
            image: "experts",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "experts plan_scatter_rows",
            symbol: "_ZN10tf_experts17plan_scatter_rowsEPKiiiS1_S1_PiS1_i",
            image: "experts",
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
            name: "tf_q36m_norm_rope",
            symbol: "tf_q36m_norm_rope",
            image: "qwen36_mtp",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 34,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q36m_attn",
            symbol: "tf_q36m_attn",
            image: "qwen36_mtp",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q36m_attn_rows",
            symbol: "tf_q36m_attn_rows",
            image: "qwen36_mtp",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 158,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q36m_attn_tree",
            symbol: "tf_q36m_attn_tree",
            image: "qwen36_mtp",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 163,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 159,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 159,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn the_ten_served_moe_plan_and_mtp_launches_are_in_the_live_registry_and_fit_every_sm_by_their_records()
 {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
