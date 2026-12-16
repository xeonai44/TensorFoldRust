//! CUDA row additions in registry.cuda; incoming values remain owed to the GPU gate on this stack.
//!
//! Port of `zig/src/core/contract/row_cuda_records.zig` (19 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_round tf_nvfp4_round_kv",
            symbol: "tf_nvfp4_round_kv",
            image: "nvfp4_round",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "embed_rows tf_embed_rows_affine",
            symbol: "tf_embed_rows_affine",
            image: "embed_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 38,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "embed_rows tf_embed_rows_tiles4",
            symbol: "tf_embed_rows_tiles4",
            image: "embed_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 20,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qk_rows tf_qk_rows_once 512 threads",
            symbol: "tf_qk_rows_once",
            image: "qk_rows",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qk_rows tf_qk_rows_round 512 threads",
            symbol: "tf_qk_rows_round",
            image: "qk_rows",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_add_rms_rows_bf16h_tail",
            symbol: "tf_add_rms_rows_bf16h_tail",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 94,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 147,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 147,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_add_rms_rows_bf16h_tail_round",
            symbol: "tf_add_rms_rows_bf16h_tail_round",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 94,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 147,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 147,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_add_rms_rows_bf16h",
            symbol: "tf_add_rms_rows_bf16h",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_moe_add_rms_rows_bf16h",
            symbol: "tf_moe_add_rms_rows_bf16h",
            image: "norms",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 62,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 16416,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_rms_rows_bf16h_parts",
            symbol: "tf_rms_rows_bf16h_parts",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_rms_rows_bf16h_parts_round",
            symbol: "tf_rms_rows_bf16h_parts_round",
            image: "norms",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 4112,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 4112,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 4112,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 4112,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 4112,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moe tf_moe_topk_sigmoid_score_warp",
            symbol: "tf_moe_topk_sigmoid_score_warp",
            image: "moe_glue",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 192,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 192,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 216,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moe tf_moe_topk_sigmoid_score_warp_128",
            symbol: "tf_moe_topk_sigmoid_score_warp_128",
            image: "moe_glue",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 58,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moe tf_moe_topk_sigmoid_score_groups",
            symbol: "tf_moe_topk_sigmoid_score_groups",
            image: "moe_glue",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 197,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 197,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 197,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 226,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
