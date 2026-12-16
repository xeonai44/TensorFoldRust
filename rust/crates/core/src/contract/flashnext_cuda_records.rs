//! Flash Next's existing CUDA launch declarations, in their original order and with every resource unchanged.
//!
//! Port of `zig/src/core/contract/flashnext_cuda_records.zig` (41 lines).

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_copy_cols",
            symbol: "fn_copy_cols",
            image: "flashnext_batch",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [Usage {
            regs: 12,
            static_: 0,
            bound: 0,
            ..Usage::DEFAULT
        }; SMS.len()],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_gdn flashnext_gdn_chain",
            symbol: "flashnext_gdn_chain",
            image: "flashnext_gdn",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 51,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 56,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 2060,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_add_streams",
            symbol: "fn_add_streams",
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
                regs: 35,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_chunks",
            symbol: "fn_attn_chunks",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 43520,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_chunks_ahead",
            symbol: "fn_attn_chunks_ahead",
            image: "flashnext_attn",
            threads: 128,
            dynamic: 77312,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 70,
                static_: 768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 73,
                static_: 768,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 73,
                static_: 768,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_gate",
            symbol: "fn_attn_gate",
            image: "flashnext_attn",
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
                regs: 23,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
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
            name: "flashnext_attn fn_attn_merge",
            symbol: "fn_attn_merge",
            image: "flashnext_attn",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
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
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_attn_prep",
            symbol: "fn_attn_prep",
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
                regs: 34,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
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
            name: "flashnext_batch fn_gdn_front",
            symbol: "fn_gdn_front",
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
            name: "flashnext_batch fn_gdn_norm",
            symbol: "fn_gdn_norm",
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_gdn_rows",
            symbol: "fn_gdn_rows",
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
            name: "flashnext_batch fn_gdn_rows_to",
            symbol: "fn_gdn_rows_to",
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
            name: "flashnext_hc fn_hc_dense_mix",
            symbol: "fn_hc_dense_mix",
            image: "flashnext_hc",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 128,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 128,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_down",
            symbol: "fn_hc_down",
            image: "flashnext_hc",
            threads: 128,
            dynamic: 11136,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 56,
                static_: 64,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 64,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 54,
                static_: 64,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 64,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 60,
                static_: 64,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_normalize",
            symbol: "fn_hc_normalize",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 16,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 16,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_dense_mix8",
            symbol: "fn_hc_dense_mix8",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_normalize_cols",
            symbol: "fn_hc_normalize_cols",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 16,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_reduce_act",
            symbol: "fn_hc_reduce_act",
            image: "flashnext_hc",
            threads: 352,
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
                regs: 63,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 4096,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_upmix",
            symbol: "fn_hc_upmix",
            image: "flashnext_hc",
            threads: 256,
            dynamic: 18688,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 69,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_writeback0",
            symbol: "fn_hc_writeback0",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 37,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_writeback_moe",
            symbol: "fn_hc_writeback_moe",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_hc_writeback_slices",
            symbol: "fn_hc_writeback_slices",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 256,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_ple_conv",
            symbol: "fn_ple_conv",
            image: "flashnext_hc",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 23,
                static_: 0,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 0,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_ple_gate",
            symbol: "fn_ple_gate",
            image: "flashnext_hc",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_qsa_pool",
            symbol: "fn_qsa_pool",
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
                regs: 39,
                static_: 1152,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_attn fn_qsa_scores",
            symbol: "fn_qsa_scores",
            image: "flashnext_attn",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_qsa_select",
            symbol: "fn_qsa_select",
            image: "flashnext_batch",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1168,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_mtp fn_row_best",
            symbol: "fn_row_best",
            image: "flashnext_mtp",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 17,
                static_: 392,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 392,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 392,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 21,
                static_: 392,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 21,
                static_: 392,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_mtp fn_row_best_max",
            symbol: "fn_row_best_max",
            image: "flashnext_mtp",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 38,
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
            Usage {
                regs: 31,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_mtp fn_row_best_sum",
            symbol: "fn_row_best_sum",
            image: "flashnext_mtp",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 27,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_hc fn_shared_scatter",
            symbol: "fn_shared_scatter",
            image: "flashnext_hc",
            threads: 256,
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
            name: "flashnext_hc fn_shared_swiglu",
            symbol: "fn_shared_swiglu",
            image: "flashnext_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 17,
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "flashnext_batch fn_ep_picks",
            symbol: "fn_ep_picks",
            image: "flashnext_batch",
            threads: 256,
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
            name: "flashnext_batch fn_shift_window",
            symbol: "fn_shift_window",
            image: "flashnext_batch",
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
            name: "flashnext_batch fn_sum_slices",
            symbol: "fn_sum_slices",
            image: "flashnext_batch",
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
            name: "norms tf_rms_rows_sums_tiles",
            symbol: "tf_rms_rows_sums_tiles",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 31,
                static_: 20612,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 20612,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 20612,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 20612,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 20612,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
