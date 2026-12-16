//! Flash Next's new tiles' CUDA records, decode's indexer and one-buffer attention among them: nvcc 13.0, 13.2, 13.3.
//!
//! Port of `zig/src/core/contract/flashnext_tile_records.zig` (56 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_fact factored prompt matmul 64x128",
            symbol: "_ZN4fact11fact_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELi2ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii",
            image: "flashnext_fact",
            threads: 256,
            dynamic: 41472,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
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
            name: "flashnext_fact factored prompt matmul 64x128 folded",
            symbol: "_ZN4fact11fact_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELi2ELb1ELb1ELb1EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii",
            image: "flashnext_fact",
            threads: 256,
            dynamic: 41472,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hcf hyper-connection down 32x192 folded",
            symbol: "_ZN3hcf10hcf_kernelILi32ELi192ELi2ELi4ELi4ELi2ELb1ELb1ELb0ELi2EEEvPK13__nv_bfloat16PKfPK5uint4S3_S3_PviiiiiiS5_S5_fiii",
            image: "flashnext_hcf",
            threads: 256,
            dynamic: 49664,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hcf hyper-connection up 64x128",
            symbol: "_ZN3hcf10hcf_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELb0ELb1ELi2EEEvPK13__nv_bfloat16PKfPK5uint4S3_S3_PviiiiiiS5_S5_fiii",
            image: "flashnext_hcf",
            threads: 256,
            dynamic: 43264,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_fexp factored experts gate and up",
            symbol: "_ZN15tf_fact_experts11fact_kernelILi2ELi2ELi1ELi4ELi2ELi3EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif",
            image: "flashnext_fexp",
            threads: 256,
            dynamic: 41472,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 125,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 116,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_fexp factored experts down",
            symbol: "_ZN15tf_fact_experts11fact_kernelILi1ELi0ELi2ELi2ELi4ELi3EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif",
            image: "flashnext_fexp",
            threads: 256,
            dynamic: 41472,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 136,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 136,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 136,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_chain_tpr",
            symbol: "fn_gdn_chain_tpr",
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
                regs: 154,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_fused",
            symbol: "fn_gdn_fused",
            image: "flashnext_batch",
            threads: 384,
            dynamic: 82496,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 138,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 142,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 142,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn qsa_tile scores",
            symbol: "_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii",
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
            name: "flashnext_attn fn_attn_fused",
            symbol: "fn_attn_fused",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 26624,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 118,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 121,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 121,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_chunks_one",
            symbol: "fn_attn_chunks_one",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 26624,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 72,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 640,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_rinv",
            symbol: "fn_hc_rinv",
            image: "flashnext_hc",
            threads: 256,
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
            name: "flashnext_hc fn_hc_mix_h",
            symbol: "fn_hc_mix_h",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 27,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "route_rows tf_route_logits_wide",
            symbol: "tf_route_logits_wide",
            image: "route_rows",
            threads: 256,
            dynamic: 55296,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 47,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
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
            name: "flashnext_batch fn_gdn_front_log",
            symbol: "fn_gdn_front_log",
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_rows_late",
            symbol: "fn_gdn_rows_late",
            image: "flashnext_batch",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 44,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_late_roll",
            symbol: "fn_late_roll",
            image: "flashnext_batch",
            threads: 256,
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
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_lanes_keep",
            symbol: "fn_gdn_lanes_keep",
            image: "flashnext_batch",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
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
            name: "flashnext_batch fn_gdn_lanes_front",
            symbol: "fn_gdn_lanes_front",
            image: "flashnext_batch",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 29,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_lanes_chain",
            symbol: "fn_gdn_lanes_chain",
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_lanes_shift",
            symbol: "fn_gdn_lanes_shift",
            image: "flashnext_batch",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_writeback_norm0",
            symbol: "fn_hc_writeback_norm0",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 59,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_writeback_norm_moe",
            symbol: "fn_hc_writeback_norm_moe",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_writeback_norm_slices",
            symbol: "fn_hc_writeback_norm_slices",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 1296,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 tf_prompt_bf16",
            symbol: "tf_prompt_bf16",
            image: "prompt16",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt16 tf_prompt_bf16_f32",
            symbol: "tf_prompt_bf16_f32",
            image: "prompt16",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hcn fn_hcn_down2",
            symbol: "fn_hcn_down2",
            image: "flashnext_hcn",
            threads: 224,
            dynamic: 13312,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 162,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 162,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 152,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 152,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hcn fn_hcn_down3",
            symbol: "fn_hcn_down3",
            image: "flashnext_hcn",
            threads: 224,
            dynamic: 19968,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 191,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 191,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 191,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 189,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 189,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hcn fn_hcn_down4",
            symbol: "fn_hcn_down4",
            image: "flashnext_hcn",
            threads: 224,
            dynamic: 26624,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 221,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
                static_: 0,
                bound: 224,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hcn fn_hcn_up3",
            symbol: "fn_hcn_up3",
            image: "flashnext_hcn",
            threads: 256,
            dynamic: 43776,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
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
];
