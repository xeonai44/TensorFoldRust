//! Ripple's two-rank DFlash2 drafter glue (ricursive_tp2_draft.cu): its served launches, sm_121 only, nvcc 13.0 base.
//!
//! Port of `zig/src/core/contract/ricursive_tp2_draft_records.zig` (28 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_attn",
            symbol: "tf_rtp2d_attn",
            image: "ricursive_tp2_draft",
            threads: 128,
            min_sm: 121,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 46,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 3616,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_conv_in",
            symbol: "tf_rtp2d_conv_in",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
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
                regs: 42,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_conv_out",
            symbol: "tf_rtp2d_conv_out",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_embed",
            symbol: "tf_rtp2d_embed",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_f2b",
            symbol: "tf_rtp2d_f2b",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_gather",
            symbol: "tf_rtp2d_gather",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 20,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_heads",
            symbol: "tf_rtp2d_heads",
            image: "ricursive_tp2_draft",
            threads: 32,
            min_sm: 121,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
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
            name: "ricursive_tp2_draft tf_rtp2d_kv_put",
            symbol: "tf_rtp2d_kv_put",
            image: "ricursive_tp2_draft",
            threads: 32,
            min_sm: 121,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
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
            name: "ricursive_tp2_draft tf_rtp2d_merge",
            symbol: "tf_rtp2d_merge",
            image: "ricursive_tp2_draft",
            threads: 32,
            min_sm: 121,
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
                regs: 34,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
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
            name: "ricursive_tp2_draft tf_rtp2d_rms",
            symbol: "tf_rtp2d_rms",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_silu",
            symbol: "tf_rtp2d_silu",
            image: "ricursive_tp2_draft",
            threads: 256,
            min_sm: 121,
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
                regs: 19,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 19,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_tp2_draft tf_rtp2d_topk",
            symbol: "tf_rtp2d_topk",
            image: "ricursive_tp2_draft",
            threads: 256,
            dynamic: 8192,
            min_sm: 121,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn ripples_two_rank_drafter_records_one_served_launch_a_symbol_on_the_ricursive_tp2_draft_image_gb10_only()
 {
    for (i, r) in CUDA.iter().enumerate() {
        assert!(r.launch.symbol.starts_with("tf_rtp2d_"));
        assert_eq!(r.launch.image, "ricursive_tp2_draft");
        assert_eq!(r.launch.min_sm, 121);
        for o in &CUDA[i + 1..] {
            assert_ne!(r.launch.symbol, o.launch.symbol);
        }
    }
}
