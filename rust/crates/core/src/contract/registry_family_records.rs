//! More family CUDA launch records, joined into the registry.
//!
//! Port of record files under `zig/src/core/contract/`. The tables are
//! functions because Rust's `Default` is not const, and they were copied by
//! generator from the Zig sources.

use super::limits::{SMS, Usage};
use super::registry_shared_attention::{CudaRecord, NONE, Override};
use crate::contract::limits::CudaLaunch;

/// Upstream: `act_situ_records.zig`.
pub mod act_situ_records {
    use super::*;

    /// Upstream: `act_situ_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 2] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_situ_rows",
                    symbol: "tf_situ_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_situ_rows, 16 rows or fewer",
                    symbol: "tf_situ_rows",
                    image: "act_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `row_cuda_records.zig`.
pub mod row_cuda_records {
    use super::*;

    /// Upstream: `row_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 14] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_round tf_nvfp4_round_kv",
                    symbol: "tf_nvfp4_round_kv",
                    image: "nvfp4_round",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows tf_embed_rows_affine",
                    symbol: "tf_embed_rows_affine",
                    image: "embed_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows tf_embed_rows_tiles4",
                    symbol: "tf_embed_rows_tiles4",
                    image: "embed_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 21,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 21,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qk_rows tf_qk_rows_once 512 threads",
                    symbol: "tf_qk_rows_once",
                    image: "qk_rows",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qk_rows tf_qk_rows_round 512 threads",
                    symbol: "tf_qk_rows_round",
                    image: "qk_rows",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_add_rms_rows_bf16h_tail",
                    symbol: "tf_add_rms_rows_bf16h_tail",
                    image: "norms",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 94,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 147,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 147,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_add_rms_rows_bf16h_tail_round",
                    symbol: "tf_add_rms_rows_bf16h_tail_round",
                    image: "norms",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 94,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 147,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 147,
                        static_: 64,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_add_rms_rows_bf16h",
                    symbol: "tf_add_rms_rows_bf16h",
                    image: "norms",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_moe_add_rms_rows_bf16h",
                    symbol: "tf_moe_add_rms_rows_bf16h",
                    image: "norms",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 62,
                        static_: 16416,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 16416,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 16416,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 16416,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 16416,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_rms_rows_bf16h_parts",
                    symbol: "tf_rms_rows_bf16h_parts",
                    image: "norms",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 16416,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 16416,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 16416,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 16416,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 16416,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_rms_rows_bf16h_parts_round",
                    symbol: "tf_rms_rows_bf16h_parts_round",
                    image: "norms",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 4112,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 4112,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 4112,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 4112,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 4112,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moe tf_moe_topk_sigmoid_score_warp",
                    symbol: "tf_moe_topk_sigmoid_score_warp",
                    image: "moe_glue",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 192,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 192,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 192,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 216,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 216,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moe tf_moe_topk_sigmoid_score_warp_128",
                    symbol: "tf_moe_topk_sigmoid_score_warp_128",
                    image: "moe_glue",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 58,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moe tf_moe_topk_sigmoid_score_groups",
                    symbol: "tf_moe_topk_sigmoid_score_groups",
                    image: "moe_glue",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 197,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 197,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 197,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 226,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 226,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `flashnext_tile_records.zig`.
pub mod flashnext_tile_records {
    use super::*;

    /// Upstream: `flashnext_tile_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 30] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_fact factored prompt matmul 64x128",
                    symbol: "_ZN4fact11fact_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELi2ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii",
                    image: "flashnext_fact",
                    threads: 256,
                    dynamic: 41472,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_fact factored prompt matmul 64x128 folded",
                    symbol: "_ZN4fact11fact_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELi2ELb1ELb1ELb1EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii",
                    image: "flashnext_fact",
                    threads: 256,
                    dynamic: 41472,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hcf hyper-connection down 32x192 folded",
                    symbol: "_ZN3hcf10hcf_kernelILi32ELi192ELi2ELi4ELi4ELi2ELb1ELb1ELb0ELi2EEEvPK13__nv_bfloat16PKfPK5uint4S3_S3_PviiiiiiS5_S5_fiii",
                    image: "flashnext_hcf",
                    threads: 256,
                    dynamic: 49664,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hcf hyper-connection up 64x128",
                    symbol: "_ZN3hcf10hcf_kernelILi64ELi128ELi2ELi4ELi3ELi2ELb0ELb0ELb1ELi2EEEvPK13__nv_bfloat16PKfPK5uint4S3_S3_PviiiiiiS5_S5_fiii",
                    image: "flashnext_hcf",
                    threads: 256,
                    dynamic: 43264,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_fexp factored experts gate and up",
                    symbol: "_ZN15tf_fact_experts11fact_kernelILi2ELi2ELi1ELi4ELi2ELi3EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif",
                    image: "flashnext_fexp",
                    threads: 256,
                    dynamic: 41472,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 125,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 125,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 125,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 116,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 116,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_fexp factored experts down",
                    symbol: "_ZN15tf_fact_experts11fact_kernelILi1ELi0ELi2ELi2ELi4ELi3EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif",
                    image: "flashnext_fexp",
                    threads: 256,
                    dynamic: 41472,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 136,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 136,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 136,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_chain_tpr",
                    symbol: "fn_gdn_chain_tpr",
                    image: "flashnext_batch",
                    threads: 256,
                    dynamic: 49664,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 129,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 129,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 129,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_fused",
                    symbol: "fn_gdn_fused",
                    image: "flashnext_batch",
                    threads: 384,
                    dynamic: 82496,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 138,
                        static_: 0,
                        bound: 384,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 142,
                        static_: 0,
                        bound: 384,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 142,
                        static_: 0,
                        bound: 384,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 166,
                        static_: 0,
                        bound: 384,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 166,
                        static_: 0,
                        bound: 384,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn qsa_tile scores",
                    symbol: "_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii",
                    image: "flashnext_attn",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 215,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 216,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 216,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 218,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 218,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_fused",
                    symbol: "fn_attn_fused",
                    image: "flashnext_attn",
                    threads: 128,
                    dynamic: 26624,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 118,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 121,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 121,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_chunks_one",
                    symbol: "fn_attn_chunks_one",
                    image: "flashnext_attn",
                    threads: 128,
                    dynamic: 26624,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 72,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 640,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hc fn_hc_rinv",
                    symbol: "fn_hc_rinv",
                    image: "flashnext_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hc fn_hc_mix_h",
                    symbol: "fn_hc_mix_h",
                    image: "flashnext_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 27,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "route_rows tf_route_logits_wide",
                    symbol: "tf_route_logits_wide",
                    image: "route_rows",
                    threads: 256,
                    dynamic: 55296,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 61,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 61,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_front_log",
                    symbol: "fn_gdn_front_log",
                    image: "flashnext_batch",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_rows_late",
                    symbol: "fn_gdn_rows_late",
                    image: "flashnext_batch",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_late_roll",
                    symbol: "fn_late_roll",
                    image: "flashnext_batch",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_lanes_keep",
                    symbol: "fn_gdn_lanes_keep",
                    image: "flashnext_batch",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_lanes_front",
                    symbol: "fn_gdn_lanes_front",
                    image: "flashnext_batch",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 29,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_lanes_chain",
                    symbol: "fn_gdn_lanes_chain",
                    image: "flashnext_batch",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 64,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_batch fn_gdn_lanes_shift",
                    symbol: "fn_gdn_lanes_shift",
                    image: "flashnext_batch",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hc fn_hc_writeback_norm0",
                    symbol: "fn_hc_writeback_norm0",
                    image: "flashnext_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 59,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hc fn_hc_writeback_norm_moe",
                    symbol: "fn_hc_writeback_norm_moe",
                    image: "flashnext_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 1296,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hc fn_hc_writeback_norm_slices",
                    symbol: "fn_hc_writeback_norm_slices",
                    image: "flashnext_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 64,
                    static_: 1296,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "prompt16 tf_prompt_bf16",
                    symbol: "tf_prompt_bf16",
                    image: "prompt16",
                    threads: 256,
                    dynamic: 98304,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 255,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "prompt16 tf_prompt_bf16_f32",
                    symbol: "tf_prompt_bf16_f32",
                    image: "prompt16",
                    threads: 256,
                    dynamic: 98304,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 255,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hcn fn_hcn_down2",
                    symbol: "fn_hcn_down2",
                    image: "flashnext_hcn",
                    threads: 224,
                    dynamic: 13312,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 152,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 152,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hcn fn_hcn_down3",
                    symbol: "fn_hcn_down3",
                    image: "flashnext_hcn",
                    threads: 224,
                    dynamic: 19968,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 191,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 191,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 191,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 189,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 189,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hcn fn_hcn_down4",
                    symbol: "fn_hcn_down4",
                    image: "flashnext_hcn",
                    threads: 224,
                    dynamic: 26624,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 221,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 222,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 222,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 206,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 206,
                        static_: 0,
                        bound: 224,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_hcn fn_hcn_up3",
                    symbol: "fn_hcn_up3",
                    image: "flashnext_hcn",
                    threads: 256,
                    dynamic: 43776,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `flashnext_tile_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 6] {
        [
            Override {
                name: "flashnext_fact factored prompt matmul 64x128",
                usage: [Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
            },
            Override {
                name: "flashnext_fexp factored experts down",
                usage: [
                    Usage {
                        regs: 136,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 136,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 136,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 120,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 120,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "flashnext_batch fn_gdn_chain_tpr",
                usage: [
                    Usage {
                        regs: 129,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 129,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 129,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 152,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 152,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "flashnext_attn qsa_tile scores",
                usage: [
                    Usage {
                        regs: 222,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 222,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 222,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 224,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 224,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "flashnext_hc fn_hc_mix_h",
                usage: [
                    Usage {
                        regs: 27,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "route_rows tf_route_logits_wide",
                usage: [
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }

    /// Upstream: `flashnext_tile_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 1] {
        [Override {
            name: "flashnext_attn fn_attn_fused",
            usage: [
                Usage {
                    regs: 118,
                    static_: 640,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 640,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 640,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 640,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 640,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        }]
    }

    /// Upstream: `flashnext_tile_records.zig` `pub const pending`.
    pub fn pending() -> [CudaRecord; 1] {
        [CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_mtp fn_row_topk",
                symbol: "fn_row_topk",
                image: "flashnext_mtp",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        }]
    }
}

/// Upstream: `window_rows_records.zig`.
pub mod window_rows_records {
    use super::*;

    /// Upstream: `window_rows_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 17] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_part_256",
                    symbol: "tf_wrows_part_256",
                    image: "window_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 96,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 104,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 104,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_merge_256",
                    symbol: "tf_wrows_merge_256",
                    image: "window_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_prompt_256",
                    symbol: "tf_wrows_prompt_256",
                    image: "window_rows",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 240,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 242,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 242,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_prompt_256_p32",
                    symbol: "tf_wrows_prompt_256_p32",
                    image: "window_rows",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 252,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_part_512",
                    symbol: "tf_wrows_part_512",
                    image: "window_rows",
                    threads: 256,
                    dynamic: 65536,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 160,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 163,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 163,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 125,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 125,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_merge_512",
                    symbol: "tf_wrows_merge_512",
                    image: "window_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 62,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_prompt_512",
                    symbol: "tf_wrows_prompt_512",
                    image: "window_rows",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 241,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 242,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 242,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_rows tf_wrows_prompt_512_p32",
                    symbol: "tf_wrows_prompt_512_p32",
                    image: "window_rows",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 249,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 254,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 254,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_part_256_pg",
                    symbol: "tf_wrows_part_256_pg",
                    image: "window_pages",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 98,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 104,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 104,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 108,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 108,
                        static_: 46208,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_merge_256_pg",
                    symbol: "tf_wrows_merge_256_pg",
                    image: "window_pages",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_prompt_256_pg",
                    symbol: "tf_wrows_prompt_256_pg",
                    image: "window_pages",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 246,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 246,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 246,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_prompt_256_p32_pg",
                    symbol: "tf_wrows_prompt_256_p32_pg",
                    image: "window_pages",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 250,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_part_512_pg",
                    symbol: "tf_wrows_part_512_pg",
                    image: "window_pages",
                    threads: 256,
                    dynamic: 65536,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 148,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 122,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 122,
                        static_: 17536,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_merge_512_pg",
                    symbol: "tf_wrows_merge_512_pg",
                    image: "window_pages",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 56,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_prompt_512_pg",
                    symbol: "tf_wrows_prompt_512_pg",
                    image: "window_pages",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 250,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 251,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 253,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 253,
                        static_: 144,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_prompt_512_p32_pg",
                    symbol: "tf_wrows_prompt_512_p32_pg",
                    image: "window_pages",
                    threads: 256,
                    dynamic: 81920,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 255,
                    static_: 144,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window_pages tf_wrows_put",
                    symbol: "tf_wrows_put",
                    image: "window_pages",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `modelopt_lane_records.zig`.
pub mod modelopt_lane_records {
    use super::*;

    /// Upstream: `modelopt_lane_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 18] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP4 16-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 17408,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 88,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP4 16-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 17408,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 50,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 50,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP4 32-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 25600,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 106,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 106,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP4 32-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 25600,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 63,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 63,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP4 64-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 41984,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 148,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 148,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP4 64-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 41984,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP8 16-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 24576,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 90,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 50,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 50,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP8 16-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 24576,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP8 32-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 32768,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 92,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 92,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 92,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP8 32-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 32768,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP8 64-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 49152,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf FP8 64-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 49152,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 64,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 40960,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 40960,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 32-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 49152,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 32-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 49152,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 64-row tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 65536,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 124,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 124,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 124,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 75,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 75,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 64-row tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 65536,
                    opt_in: true,
                },
                usage: [Usage {
                    regs: 64,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `nvfp4_fact_records.zig`.
pub mod nvfp4_fact_records {
    use super::*;

    /// Upstream: `nvfp4_fact_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 12] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts tf_nvfp4_fact_swiglu",
                    symbol: "tf_nvfp4_fact_swiglu",
                    image: "nvfp4_experts",
                    threads: 128,
                    dynamic: 34816,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 249,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 249,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts tf_nvfp4_fact_down_f32",
                    symbol: "tf_nvfp4_fact_down_f32",
                    image: "nvfp4_experts",
                    threads: 256,
                    dynamic: 34816,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 185,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 186,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 178,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 141,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 141,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode waves gate-up",
                    symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 128,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 101,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 106,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 134,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 130,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode waves down f32",
                    symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 128,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 79,
                        static_: 25600,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 82,
                        static_: 25600,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 101,
                        static_: 25600,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 108,
                        static_: 25600,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode half gate-up",
                    symbol: "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 128,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 85,
                        static_: 26624,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 26624,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 26624,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 26624,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode gate-up, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 103,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 139,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 124,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode down f32, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 102,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode down bf16, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi3ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 102,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode up relu2, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi1ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 102,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode waves gate-up, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 103,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 140,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 8704,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 124,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode waves down f32, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6400,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 92,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts decode half gate-up, 1 warp",
                    symbol: "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                    image: "nvfp4_experts",
                    threads: 32,
                    dynamic: 0,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 85,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 87,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 93,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `nvfp4_experts32_records.zig`.
pub mod nvfp4_experts32_records {
    use super::*;

    /// Upstream: `nvfp4_experts32_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 10] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_decode32_swiglu",
                    symbol: "tf_nvfp4_decode32_swiglu",
                    image: "nvfp4_experts32",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_decode32_down_f32",
                    symbol: "tf_nvfp4_decode32_down_f32",
                    image: "nvfp4_experts32",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_decode32_down_bf16",
                    symbol: "tf_nvfp4_decode32_down_bf16",
                    image: "nvfp4_experts32",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 93,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_prompt32_swiglu",
                    symbol: "tf_nvfp4_prompt32_swiglu",
                    image: "nvfp4_experts32",
                    threads: 128,
                    dynamic: 33280,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 252,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 252,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 252,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 226,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 226,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_prompt32_down",
                    symbol: "tf_nvfp4_prompt32_down",
                    image: "nvfp4_experts32",
                    threads: 256,
                    dynamic: 33280,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 140,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 140,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_nz5_decode32_swiglu",
                    symbol: "tf_nvfp4_nz5_decode32_swiglu",
                    image: "nvfp4_experts32",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_nz5_decode32_down_f32",
                    symbol: "tf_nvfp4_nz5_decode32_down_f32",
                    image: "nvfp4_experts32",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_nz5_decode32_down_bf16",
                    symbol: "tf_nvfp4_nz5_decode32_down_bf16",
                    image: "nvfp4_experts32",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_nz5_prompt32_swiglu",
                    symbol: "tf_nvfp4_nz5_prompt32_swiglu",
                    image: "nvfp4_experts32",
                    threads: 128,
                    dynamic: 33280,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 253,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 253,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 253,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 228,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 228,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nvfp4_experts32 tf_nvfp4_nz5_prompt32_down",
                    symbol: "tf_nvfp4_nz5_prompt32_down",
                    image: "nvfp4_experts32",
                    threads: 256,
                    dynamic: 33280,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 142,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 142,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `nvfp4_experts32_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 7] {
        [
            Override {
                name: "nvfp4_experts32 tf_nvfp4_prompt32_swiglu",
                usage: [
                    Usage {
                        regs: 252,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 252,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 252,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 225,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 225,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "nvfp4_experts32 tf_nvfp4_prompt32_down",
                usage: [
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "nvfp4_experts32 tf_nvfp4_nz5_decode32_swiglu",
                usage: [
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 125,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 125,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "nvfp4_experts32 tf_nvfp4_nz5_decode32_down_f32",
                usage: [Usage {
                    regs: 94,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
            },
            Override {
                name: "nvfp4_experts32 tf_nvfp4_nz5_decode32_down_bf16",
                usage: [Usage {
                    regs: 94,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
            },
            Override {
                name: "nvfp4_experts32 tf_nvfp4_nz5_prompt32_swiglu",
                usage: [
                    Usage {
                        regs: 253,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 253,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 253,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 226,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 226,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "nvfp4_experts32 tf_nvfp4_nz5_prompt32_down",
                usage: [
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 154,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }
}

/// Upstream: `experts_bf16_records.zig`.
pub mod experts_bf16_records {
    use super::*;

    /// Upstream: `experts_bf16_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 7] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_up",
                    symbol: "tf_bf16_experts_up",
                    image: "experts_bf16",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_down_f32",
                    symbol: "tf_bf16_experts_down_f32",
                    image: "experts_bf16",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_down_bf16",
                    symbol: "tf_bf16_experts_down_bf16",
                    image: "experts_bf16",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_prompt_up",
                    symbol: "tf_bf16_experts_prompt_up",
                    image: "experts_bf16",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_prompt_down_f32",
                    symbol: "tf_bf16_experts_prompt_down_f32",
                    image: "experts_bf16",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_prompt_down_bf16",
                    symbol: "tf_bf16_experts_prompt_down_bf16",
                    image: "experts_bf16",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 162,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_bf16 tf_bf16_experts_pack",
                    symbol: "tf_bf16_experts_pack",
                    image: "experts_bf16",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `experts_bf16_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 3] {
        [
            Override {
                name: "experts_bf16 tf_bf16_experts_prompt_up",
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "experts_bf16 tf_bf16_experts_prompt_down_f32",
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "experts_bf16 tf_bf16_experts_prompt_down_bf16",
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }

    /// Upstream: `experts_bf16_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 3] {
        [
            Override {
                name: "experts_bf16 tf_bf16_experts_up",
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "experts_bf16 tf_bf16_experts_down_f32",
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "experts_bf16 tf_bf16_experts_down_bf16",
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 84,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }
}

/// Upstream: `experts_mxfp4_records.zig`.
pub mod experts_mxfp4_records {
    use super::*;

    /// Upstream: `experts_mxfp4_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 6] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_mxfp4 tf_mxfp4_experts_down_f32",
                    symbol: "tf_mxfp4_experts_down_f32",
                    image: "experts_mxfp4",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 88,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 89,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 89,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_mxfp4 tf_mxfp4_experts_down_bf16",
                    symbol: "tf_mxfp4_experts_down_bf16",
                    image: "experts_mxfp4",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 88,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 89,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 89,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_mxfp4 tf_mxfp4_experts_prompt_down_f32",
                    symbol: "tf_mxfp4_experts_prompt_down_f32",
                    image: "experts_mxfp4",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 205,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 205,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_mxfp4 tf_mxfp4_experts_prompt_down_bf16",
                    symbol: "tf_mxfp4_experts_prompt_down_bf16",
                    image: "experts_mxfp4",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 205,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 205,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_mxfp4 tf_mxfp4_experts_up_situ",
                    symbol: "tf_mxfp4_experts_up_situ",
                    image: "experts_mxfp4",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 134,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 134,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "experts_mxfp4 tf_mxfp4_experts_prompt_up_situ",
                    symbol: "tf_mxfp4_experts_prompt_up_situ",
                    image: "experts_mxfp4",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 168,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 198,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 198,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `lane_half_records.zig`.
pub mod lane_half_records {
    use super::*;

    /// Upstream: `lane_half_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 16-row half tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 16896,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 16-row half tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 16896,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 16-row half tile, fp32 out",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi32ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 16896,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 70,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 16-row half tile, fp32 out, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 16896,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row half tile",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 24576,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 71,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 71,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 71,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row half tile, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 24576,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row half tile, fp32 out",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 24576,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 71,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 71,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 71,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row half tile, fp32 out, cluster of 8",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 24576,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `lane_fused_records.zig`.
pub mod lane_fused_records {
    use super::*;

    /// Upstream: `lane_fused_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 16-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 25088,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 fp32 out 16-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 25088,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 32-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 33280,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf MXFP8 fp32 out 32-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi2ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 33280,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 16-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 40960,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 55,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 55,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 fp32 out 16-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 40960,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 55,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 55,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 32-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 49152,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 114,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qmmf BF16 fp32 out 32-row tile, fused slices",
                    symbol: "_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
                    image: "qmmf",
                    threads: 128,
                    dynamic: 49152,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 114,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 78,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `pocket_records.zig`.
pub mod pocket_records {
    use super::*;

    /// Upstream: `pocket_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 4] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_pocket_in",
                    symbol: "tf_pocket_in",
                    image: "nemotron_ops",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_pocket_in_rows",
                    symbol: "tf_pocket_in_rows",
                    image: "nemotron_ops",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_pocket_out",
                    symbol: "tf_pocket_out",
                    image: "nemotron_ops",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 256,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 63,
                        static_: 256,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 63,
                        static_: 256,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 256,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 256,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_pocket_out_rows",
                    symbol: "tf_pocket_out_rows",
                    image: "nemotron_ops",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 40,
                        static_: 4096,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4096,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4096,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 4096,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 4096,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `pocket_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 1] {
        [Override {
            name: "nemotron_ops tf_pocket_in",
            usage: [
                Usage {
                    regs: 31,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        }]
    }
}

/// Upstream: `minimax_cuda_records.zig`.
pub mod minimax_cuda_records {
    use super::*;

    /// Upstream: `minimax_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 20] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_embed",
                    symbol: "tf_mm3_embed",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 14,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_norm",
                    symbol: "tf_mm3_norm",
                    image: "minimax_m3",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_add_norm",
                    symbol: "tf_mm3_add_norm",
                    image: "minimax_m3",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 128,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_prep",
                    symbol: "tf_mm3_prep",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 42,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3_attn tf_mm3_index_scores_tc",
                    symbol: "tf_mm3_index_scores_tc",
                    image: "minimax_m3_attn",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 76,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 75,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 75,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3_attn tf_mm3_index_select",
                    symbol: "tf_mm3_index_select",
                    image: "minimax_m3_attn",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 60,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3_attn tf_mm3_attn_prompt_tc",
                    symbol: "tf_mm3_attn_prompt_tc",
                    image: "minimax_m3_attn",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 176,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 176,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 176,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 165,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 165,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_swiglu_oai",
                    symbol: "tf_mm3_swiglu_oai",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_router",
                    symbol: "tf_mm3_router",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 37,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 37,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_route",
                    symbol: "tf_mm3_route",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_moe_partial",
                    symbol: "tf_mm3_moe_partial",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_top1",
                    symbol: "tf_mm3_top1",
                    image: "minimax_m3",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 14,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_put_words",
                    symbol: "tf_mm3_put_words",
                    image: "minimax_m3",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 8,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 8,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 8,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_tap",
                    symbol: "tf_mm3_tap",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 12,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_markov",
                    symbol: "tf_mm3_markov",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_vit_rope",
                    symbol: "tf_mm3_vit_rope",
                    image: "minimax_m3",
                    threads: 64,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_splice",
                    symbol: "tf_mm3_splice",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_top1f",
                    symbol: "tf_mm3_top1f",
                    image: "minimax_m3",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 12,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 13,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 13,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_pick_merge",
                    symbol: "tf_mm3_pick_merge",
                    image: "minimax_m3",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "minimax_m3 tf_mm3_patch_embed",
                    symbol: "tf_mm3_patch_embed",
                    image: "minimax_m3",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 40,
                    static_: 8320,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `minimax_cuda_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 2] {
        [
            Override {
                name: "minimax_m3_attn tf_mm3_index_select",
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 56,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 59,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 59,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "minimax_m3 tf_mm3_route",
                usage: [
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }

    /// Upstream: `minimax_cuda_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 2] {
        [
            Override {
                name: "minimax_m3 tf_mm3_prep",
                usage: [
                    Usage {
                        regs: 42,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4096,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "minimax_m3_attn tf_mm3_attn_prompt_tc",
                usage: [
                    Usage {
                        regs: 176,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 176,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 176,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 169,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 169,
                        static_: 35840,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }
}

/// Upstream: `bytehinge_cuda_records.zig`.
pub mod bytehinge_cuda_records {
    use super::*;

    /// Upstream: `bytehinge_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 5] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows bh_embed_equal",
                    symbol: "bh_embed_equal",
                    image: "embed_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows bh_embed_lookup",
                    symbol: "bh_embed_lookup",
                    image: "embed_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows bh_embed_lookup_short",
                    symbol: "bh_embed_lookup_short",
                    image: "embed_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows bh_embed_pack",
                    symbol: "bh_embed_pack",
                    image: "embed_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "embed_rows bh_embed_restore",
                    symbol: "bh_embed_restore",
                    image: "embed_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `bytehinge_cuda_records.zig` `pub const cuda_131`.
    pub fn cuda_131() -> [Override; 2] {
        [
            Override {
                name: "embed_rows bh_embed_pack",
                usage: [
                    Usage {
                        regs: 32,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "embed_rows bh_embed_restore",
                usage: [Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
            },
        ]
    }

    /// Upstream: `bytehinge_cuda_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 2] {
        [
            Override {
                name: "embed_rows bh_embed_pack",
                usage: [
                    Usage {
                        regs: 32,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "embed_rows bh_embed_restore",
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }

    /// Upstream: `bytehinge_cuda_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 2] {
        [
            Override {
                name: "embed_rows bh_embed_lookup_short",
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "embed_rows bh_embed_restore",
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }

    /// Upstream: `bytehinge_cuda_records.zig` `pub const cuda_134`.
    pub fn cuda_134() -> [Override; 2] {
        [
            Override {
                name: "embed_rows bh_embed_lookup_short",
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "embed_rows bh_embed_restore",
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }
}

/// Upstream: `ernie5_5_records.zig`.
pub mod ernie5_5_records {
    use super::*;

    /// Upstream: `ernie5_5_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 16] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_out_gate",
                    symbol: "tf_ernie55_out_gate",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 31,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_inv_rope",
                    symbol: "tf_ernie55_inv_rope",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_inv_rope_heads",
                    symbol: "tf_ernie55_inv_rope_heads",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_vha",
                    symbol: "tf_ernie55_vha",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 74,
                        static_: 8192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 8192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 8192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 8192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 8192,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_vha_z_part",
                    symbol: "tf_ernie55_vha_z_part",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 54,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 54,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_vha_out_part",
                    symbol: "tf_ernie55_vha_out_part",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 4096,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca_attn tf_ernie55_hca_chunks",
                    symbol: "tf_ernie55_hca_chunks",
                    image: "ernie5_5_hca_attn",
                    threads: 256,
                    min_sm: 80,
                    dynamic: 83328,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 123,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 123,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 hca tf_ernie55_hca_compress",
                    symbol: "tf_ernie55_hca_compress",
                    image: "ernie5_5_hca",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 mhc tf_ernie55_hc_head",
                    symbol: "tf_ernie55_hc_head",
                    image: "ernie5_5_mhc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 34,
                        static_: 196,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 196,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 196,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 196,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 196,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 mhc tf_ernie55_mhc_post",
                    symbol: "tf_ernie55_mhc_post",
                    image: "ernie5_5_mhc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 index tf_ernie55_index_key",
                    symbol: "tf_ernie55_index_key",
                    image: "ernie5_5_index",
                    threads: 32,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 head tf_ernie55_multimax",
                    symbol: "tf_ernie55_multimax",
                    image: "ernie5_5_head",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 index tf_ernie55_window_merge",
                    symbol: "tf_ernie55_window_merge",
                    image: "ernie5_5_index",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 4,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 mhc tf_ernie55_mhc_pre",
                    symbol: "tf_ernie55_mhc_pre",
                    image: "ernie5_5_mhc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 40,
                    static_: 948,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 mhc tf_ernie55_mhc_pre_broadcast",
                    symbol: "tf_ernie55_mhc_pre_broadcast",
                    image: "ernie5_5_mhc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 948,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 948,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 948,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 948,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 948,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ernie5_5 moe tf_ernie55_route",
                    symbol: "tf_ernie55_route",
                    image: "ernie5_5_moe",
                    threads: 64,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 40,
                        static_: 5272,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 45,
                        static_: 5272,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 45,
                        static_: 5272,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 50,
                        static_: 5272,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 50,
                        static_: 5272,
                        bound: 64,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `moss_image_cuda_records.zig`.
pub mod moss_image_cuda_records {
    use super::*;

    /// Upstream: `moss_image_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 5] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss_image tf_moss_norm",
                    symbol: "tf_moss_norm",
                    image: "moss_image",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss_image tf_moss_qk",
                    symbol: "tf_moss_qk",
                    image: "moss_image",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss_image tf_moss_situ",
                    symbol: "tf_moss_situ",
                    image: "moss_image",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss_image tf_moss_gate_add",
                    symbol: "tf_moss_gate_add",
                    image: "moss_image",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 11,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 11,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 11,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit vision_kernel<128, 8> (MOSS-Image)",
                    symbol: "_ZN20tf_prefill_attention13vision_kernelILi128ELi8EEEvPK13__nv_bfloat16PS1_iif",
                    image: "prefill_attention",
                    threads: 256,
                    dynamic: 69632,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 178,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 178,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 178,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 170,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 170,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream walks run `registry.checkCuda`; this one pins every table's size.
    #[test]
    fn the_family_tables_are_whole() {
        assert_eq!(act_situ_records::cuda().len(), 2);
        assert_eq!(row_cuda_records::cuda().len(), 14);
        assert_eq!(flashnext_tile_records::cuda().len(), 30);
        assert_eq!(flashnext_tile_records::cuda_132().len(), 6);
        assert_eq!(flashnext_tile_records::cuda_133().len(), 1);
        assert_eq!(flashnext_tile_records::pending().len(), 1);
        assert_eq!(window_rows_records::cuda().len(), 17);
        assert_eq!(modelopt_lane_records::cuda().len(), 18);
        assert_eq!(nvfp4_fact_records::cuda().len(), 12);
        assert_eq!(nvfp4_experts32_records::cuda().len(), 10);
        assert_eq!(nvfp4_experts32_records::cuda_133().len(), 7);
        assert_eq!(experts_bf16_records::cuda().len(), 7);
        assert_eq!(experts_bf16_records::cuda_132().len(), 3);
        assert_eq!(experts_bf16_records::cuda_133().len(), 3);
        assert_eq!(experts_mxfp4_records::cuda().len(), 6);
        assert_eq!(lane_half_records::cuda().len(), 8);
        assert_eq!(lane_fused_records::cuda().len(), 8);
        assert_eq!(pocket_records::cuda().len(), 4);
        assert_eq!(pocket_records::cuda_132().len(), 1);
        assert_eq!(minimax_cuda_records::cuda().len(), 20);
        assert_eq!(minimax_cuda_records::cuda_132().len(), 2);
        assert_eq!(minimax_cuda_records::cuda_133().len(), 2);
        assert_eq!(bytehinge_cuda_records::cuda().len(), 5);
        assert_eq!(bytehinge_cuda_records::cuda_131().len(), 2);
        assert_eq!(bytehinge_cuda_records::cuda_132().len(), 2);
        assert_eq!(bytehinge_cuda_records::cuda_133().len(), 2);
        assert_eq!(bytehinge_cuda_records::cuda_134().len(), 2);
        assert_eq!(ernie5_5_records::cuda().len(), 16);
        assert_eq!(moss_image_cuda_records::cuda().len(), 5);
    }
}

/// Upstream: `inkling2_attn_records.zig`.
pub mod inkling2_attn_records {
    use super::*;

    /// Upstream: `inkling2_attn_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 6] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_attn tf_ink2_prep",
                    symbol: "tf_ink2_prep",
                    image: "inkling2_attn",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_attn tf_ink2_rel_table",
                    symbol: "tf_ink2_rel_table",
                    image: "inkling2_attn",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 31,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_attn tf_ink2_attn",
                    symbol: "tf_ink2_attn",
                    image: "inkling2_attn",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 208,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 208,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 208,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 188,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 188,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_attn tf_ink2_attn_fold",
                    symbol: "tf_ink2_attn_fold",
                    image: "inkling2_attn",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 254,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 254,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 254,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 255,
                        static_: 34816,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_attn tf_ink2_merge",
                    symbol: "tf_ink2_merge",
                    image: "inkling2_attn",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_pattn tf_ink2_attn_prompt",
                    symbol: "tf_ink2_attn_prompt",
                    image: "inkling2_pattn",
                    threads: 256,
                    min_sm: 80,
                    dynamic: 98304,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 255,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `inkling2_attn_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 0] {
        []
    }

    /// Upstream: `inkling2_attn_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 1] {
        [Override {
            name: "inkling2_attn tf_ink2_attn",
            usage: [
                Usage {
                    regs: 208,
                    static_: 34816,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 208,
                    static_: 34816,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 208,
                    static_: 34816,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 34816,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 34816,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        }]
    }
}

/// Upstream: `inkling2_ops_records.zig`.
pub mod inkling2_ops_records {
    use super::*;

    /// Upstream: `inkling2_ops_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 18] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_embed",
                    symbol: "tf_ink2_embed",
                    image: "inkling2_ops",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 21,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 19,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 19,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_mix",
                    symbol: "tf_ink2_mix",
                    image: "inkling2_ops",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_mix_roles",
                    symbol: "tf_ink2_mix_roles",
                    image: "inkling2_ops",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_mix_rows",
                    symbol: "tf_ink2_mix_rows",
                    image: "inkling2_ops",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_rowdot",
                    symbol: "tf_ink2_rowdot",
                    image: "inkling2_ops",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_rowdot_stream",
                    symbol: "tf_ink2_rowdot_stream",
                    image: "inkling2_ops",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 78,
                        static_: 24576,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 86,
                        static_: 24576,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 86,
                        static_: 24576,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 24576,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 24576,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_topk",
                    symbol: "tf_ink2_topk",
                    image: "inkling2_ops",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 384,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 23,
                        static_: 384,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 23,
                        static_: 384,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 384,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 384,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_conv",
                    symbol: "tf_ink2_conv",
                    image: "inkling2_ops",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_conv_rewind",
                    symbol: "tf_ink2_conv_rewind",
                    image: "inkling2_ops",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_softcap",
                    symbol: "tf_ink2_softcap",
                    image: "inkling2_ops",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_top1",
                    symbol: "tf_ink2_top1",
                    image: "inkling2_ops",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 13,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_race1",
                    symbol: "tf_ink2_race1",
                    image: "inkling2_ops",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 19,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_tobf",
                    symbol: "tf_ink2_tobf",
                    image: "inkling2_ops",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 12,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_put_words",
                    symbol: "tf_ink2_put_words",
                    image: "inkling2_ops",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 8,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 8,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 8,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_rowdot_tiles",
                    symbol: "tf_ink2_rowdot_tiles",
                    image: "inkling2_rows",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 98,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 106,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 106,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_rowdot_tiles_bf16",
                    symbol: "tf_ink2_rowdot_tiles_bf16",
                    image: "inkling2_rows",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 97,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 97,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 97,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged",
                    symbol: "tf_ink2_rowdot_tiles_bf16_staged",
                    image: "inkling2_rows",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 125,
                    static_: 12288,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 ops tf_ink2_prompt_tail",
                    symbol: "tf_ink2_prompt_tail",
                    image: "inkling2_rows",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `inkling2_ops_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 0] {
        []
    }

    /// Upstream: `inkling2_ops_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 4] {
        [
            Override {
                name: "inkling2 ops tf_ink2_mix",
                usage: [
                    Usage {
                        regs: 76,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 74,
                        static_: 45712,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "inkling2 ops tf_ink2_rowdot",
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "inkling2 ops tf_ink2_rowdot_tiles",
                usage: [
                    Usage {
                        regs: 98,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "inkling2 ops tf_ink2_prompt_tail",
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 23,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 23,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }
}

/// Upstream: `inkling2_dspark_records.zig`.
pub mod inkling2_dspark_records {
    use super::*;

    /// Upstream: `inkling2_dspark_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 20] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_mix",
                    symbol: "tf_ink2_dsp_mix",
                    image: "inkling2_dspark",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_addnorm",
                    symbol: "tf_ink2_dsp_addnorm",
                    image: "inkling2_dspark",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 128,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_qk",
                    symbol: "tf_ink2_dsp_qk",
                    image: "inkling2_dspark",
                    threads: 64,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 28,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_attn",
                    symbol: "tf_ink2_dsp_attn",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 67,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 69,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 69,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 46,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_merge",
                    symbol: "tf_ink2_dsp_merge",
                    image: "inkling2_dspark",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_swiglu_rows_expf (Inkling 2 DSpark)",
                    symbol: "tf_swiglu_rows_expf",
                    image: "act_rows",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_ctx",
                    symbol: "tf_ink2_dsp_ctx",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 47,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_rnn",
                    symbol: "tf_ink2_dsp_rnn",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_vocab",
                    symbol: "tf_ink2_dsp_vocab",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 21,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_pick_merge",
                    symbol: "tf_ink2_dsp_pick_merge",
                    image: "inkling2_dspark",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_qk_many",
                    symbol: "tf_ink2_dsp_qk_many",
                    image: "inkling2_dspark",
                    threads: 64,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 128,
                        bound: 64,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_attn_many",
                    symbol: "tf_ink2_dsp_attn_many",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 75,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 57,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 57,
                        static_: 48192,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_merge_many",
                    symbol: "tf_ink2_dsp_merge_many",
                    image: "inkling2_dspark",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_ctx_many",
                    symbol: "tf_ink2_dsp_ctx_many",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_rnn_many",
                    symbol: "tf_ink2_dsp_rnn_many",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_pick_many",
                    symbol: "tf_ink2_dsp_pick_many",
                    image: "inkling2_dspark",
                    threads: 1024,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 23,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 256,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_vocab_rows",
                    symbol: "tf_ink2_dsp_vocab_rows",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_dsp_pick_rows",
                    symbol: "tf_ink2_dsp_pick_rows",
                    image: "inkling2_dspark",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_mini_tap",
                    symbol: "tf_ink2_mini_tap",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 12,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2 dspark tf_ink2_mini_hidden",
                    symbol: "tf_ink2_mini_hidden",
                    image: "inkling2_dspark",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 5120,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `inkling2_dspark_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 0] {
        []
    }

    /// Upstream: `inkling2_dspark_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 0] {
        []
    }
}

/// Upstream: `inkling2_experts_records.zig`.
pub mod inkling2_experts_records {
    use super::*;

    /// Upstream: `inkling2_experts_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 28] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_experts tf_ink2x_group",
                    symbol: "tf_ink2x_group",
                    image: "inkling2_experts",
                    threads: 1024,
                    min_sm: 80,
                    dynamic: 27648,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 28,
                        static_: 144,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 144,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 144,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 144,
                        bound: 1024,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 144,
                        bound: 1024,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_experts tf_ink2x_rows",
                    symbol: "tf_ink2x_rows",
                    image: "inkling2_experts",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 156,
                        static_: 32832,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 156,
                        static_: 32832,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 156,
                        static_: 32832,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 144,
                        static_: 32832,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 144,
                        static_: 32832,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_experts tf_ink2x_wide",
                    symbol: "tf_ink2x_wide",
                    image: "inkling2_experts",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 167,
                        static_: 4224,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 165,
                        static_: 4224,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 165,
                        static_: 4224,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 4224,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 4224,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_grouped_wide_2 (Inkling 2)",
                    symbol: "tf_exl3_grouped_wide_2",
                    image: "exl3_experts",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 32896,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 32896,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 32896,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 140,
                        static_: 32896,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 140,
                        static_: 32896,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_gateup_capped (Inkling 2)",
                    symbol: "tf_exl3_gateup_capped",
                    image: "exl3_experts",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_vision tf_ink2v_embed",
                    symbol: "tf_ink2v_embed",
                    image: "inkling2_vision",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_vision tf_ink2v_rope",
                    symbol: "tf_ink2v_rope",
                    image: "inkling2_vision",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_pointwise_gamma (Inkling 2)",
                    symbol: "tf_vit_pointwise_gamma",
                    image: "vit",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_modelopt tf_ink2moe_plan",
                    symbol: "tf_ink2moe_plan",
                    image: "inkling2_modelopt",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 44,
                        static_: 2048,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 2048,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 2048,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 2048,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 2048,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_modelopt tf_ink2moe_up",
                    symbol: "tf_ink2moe_up",
                    image: "inkling2_modelopt",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 96,
                        static_: 5120,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 5120,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 5120,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 111,
                        static_: 5120,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 111,
                        static_: 5120,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_modelopt tf_ink2moe_prompt_up",
                    symbol: "tf_ink2moe_prompt_up",
                    image: "inkling2_modelopt",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 230,
                        static_: 47104,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 230,
                        static_: 47104,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 230,
                        static_: 47104,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 245,
                        static_: 47104,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 245,
                        static_: 47104,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_modelopt tf_ink2moe_act",
                    symbol: "tf_ink2moe_act",
                    image: "inkling2_modelopt",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_modelopt tf_ink2moe_combine",
                    symbol: "tf_ink2moe_combine",
                    image: "inkling2_modelopt",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 19,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_ar",
                    symbol: "tf_ink2_loop_ar",
                    image: "inkling2_loop_math",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 656,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_messages",
                    symbol: "tf_ink2_loop_messages",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 272,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 272,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 272,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 272,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 272,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate",
                    symbol: "tf_ink2_loop_gate",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 392,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 392,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 392,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 392,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 392,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate_down",
                    symbol: "tf_ink2_loop_gate_down",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate_down_roles",
                    symbol: "tf_ink2_loop_gate_down_roles",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 20,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 264,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate_up",
                    symbol: "tf_ink2_loop_gate_up",
                    image: "inkling2_loop_math",
                    threads: 64,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 100,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 105,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 105,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 105,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 105,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate_up_roles",
                    symbol: "tf_ink2_loop_gate_up_roles",
                    image: "inkling2_loop_math",
                    threads: 64,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 100,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 105,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 105,
                        static_: 2048,
                        bound: 64,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_project_qkv",
                    symbol: "tf_ink2_loop_project_qkv",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 35,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 2048,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_project_qkv_prompt",
                    symbol: "tf_ink2_loop_project_qkv_prompt",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 81,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 24576,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_qkv_rows1",
                    symbol: "tf_ink2_loop_qkv_rows1",
                    image: "inkling2_loop_math",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 4736,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 4736,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 4736,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 86,
                        static_: 4736,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 86,
                        static_: 4736,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_qkv_rows4",
                    symbol: "tf_ink2_loop_qkv_rows4",
                    image: "inkling2_loop_math",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 5120,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 5120,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 5120,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 5120,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 5120,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_qkv_rows16",
                    symbol: "tf_ink2_loop_qkv_rows16",
                    image: "inkling2_loop_math",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 90,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 103,
                        static_: 6656,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_round_bf16",
                    symbol: "tf_ink2_loop_round_bf16",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 10,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate_down_prompt",
                    symbol: "tf_ink2_loop_gate_down_prompt",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 60,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 66,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 66,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "inkling2_loop_math tf_ink2_loop_gate_down_prompt_roles",
                    symbol: "tf_ink2_loop_gate_down_prompt_roles",
                    image: "inkling2_loop_math",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 60,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 66,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 66,
                        static_: 45088,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `inkling2_experts_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 0] {
        []
    }

    /// Upstream: `inkling2_experts_records.zig` `pub const cuda_133`.
    pub fn cuda_133() -> [Override; 0] {
        []
    }
}

/// Upstream: `inkling2_cuda_records.zig`.
pub mod inkling2_cuda_records {
    use super::*;

    /// Upstream: `inkling2_cuda_records.zig:7  pub const cuda`.
    pub fn cuda() -> Vec<CudaRecord> {
        let mut out = inkling2_attn_records::cuda().to_vec();
        out.extend_from_slice(&inkling2_ops_records::cuda());
        out.extend_from_slice(&inkling2_dspark_records::cuda());
        out.extend_from_slice(&inkling2_experts_records::cuda());
        out
    }

    /// Upstream: `inkling2_cuda_records.zig:8  pub const cuda_132`.
    pub fn cuda_132() -> Vec<Override> {
        let mut out = inkling2_attn_records::cuda_132().to_vec();
        out.extend_from_slice(&inkling2_ops_records::cuda_132());
        out.extend_from_slice(&inkling2_dspark_records::cuda_132());
        out.extend_from_slice(&inkling2_experts_records::cuda_132());
        out
    }

    /// Upstream: `inkling2_cuda_records.zig:9  pub const cuda_133`.
    pub fn cuda_133() -> Vec<Override> {
        let mut out = inkling2_attn_records::cuda_133().to_vec();
        out.extend_from_slice(&inkling2_ops_records::cuda_133());
        out.extend_from_slice(&inkling2_dspark_records::cuda_133());
        out.extend_from_slice(&inkling2_experts_records::cuda_133());
        out
    }
}

/// Upstream: `inkling2_dflash2_cuda_records.zig`.
pub mod inkling2_dflash2_cuda_records {
    use super::*;

    /// One launch with the same bound and static bytes on every SM.
    fn record(
        name: &'static str,
        symbol: &'static str,
        threads: u32,
        bound: u32,
        regs: [u32; 5],
        static_: u32,
    ) -> CudaRecord {
        CudaRecord {
            launch: CudaLaunch {
                name,
                symbol,
                image: "inkling2_dflash2",
                threads,
                ..CudaLaunch::default()
            },
            usage: std::array::from_fn(|i| Usage {
                regs: regs[i],
                static_,
                bound,
                local: 0,
            }),
            ..CudaRecord::default()
        }
    }

    /// Upstream: `inkling2_dflash2_cuda_records.zig:15  pub const cuda`.
    pub fn cuda() -> [CudaRecord; 11] {
        [
            record(
                "inkling2_dflash2 tf_ink2_df2_embed",
                "tf_ink2_df2_embed",
                256,
                256,
                [24, 24, 24, 34, 34],
                32,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_norm16",
                "tf_ink2_df2_norm16",
                256,
                256,
                [22, 22, 22, 29, 29],
                32,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_norm",
                "tf_ink2_df2_norm",
                256,
                256,
                [20, 20, 20, 40, 40],
                32,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_conv",
                "tf_ink2_df2_conv",
                256,
                256,
                [22, 22, 22, 22, 22],
                0,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_ctx_kv",
                "tf_ink2_df2_ctx_kv",
                32,
                32,
                [31, 31, 32, 38, 38],
                512,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_block_qkv",
                "tf_ink2_df2_block_qkv",
                32,
                32,
                [30, 29, 30, 36, 36],
                512,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_attend",
                "tf_ink2_df2_attend",
                32,
                32,
                [64, 126, 80, 80, 80],
                0,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_attend_merge",
                "tf_ink2_df2_attend_merge",
                32,
                32,
                [56, 54, 51, 54, 54],
                0,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_silu_mul",
                "tf_ink2_df2_silu_mul",
                256,
                0,
                [16, 16, 16, 16, 16],
                0,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_topk16",
                "tf_ink2_df2_topk16",
                256,
                256,
                [40, 40, 40, 52, 52],
                3076,
            ),
            record(
                "inkling2_dflash2 tf_ink2_df2_walk",
                "tf_ink2_df2_walk",
                256,
                256,
                [31, 34, 34, 40, 40],
                516,
            ),
        ]
    }
}

#[cfg(test)]
mod inkling2_tests {
    use super::*;

    /// Upstream: `inkling2_dflash2_cuda_records.zig:29  test "DFlash2 launch
    /// records cover every production symbol"`, and the joins' sizes.
    #[test]
    fn the_inkling2_records_join() {
        assert_eq!(inkling2_dflash2_cuda_records::cuda().len(), 11);
        assert_eq!(
            inkling2_cuda_records::cuda().len(),
            inkling2_attn_records::cuda().len()
                + inkling2_ops_records::cuda().len()
                + inkling2_dspark_records::cuda().len()
                + inkling2_experts_records::cuda().len()
        );
        assert_eq!(
            inkling2_cuda_records::cuda_132().len(),
            inkling2_attn_records::cuda_132().len()
                + inkling2_ops_records::cuda_132().len()
                + inkling2_dspark_records::cuda_132().len()
                + inkling2_experts_records::cuda_132().len()
        );
        assert_eq!(
            inkling2_cuda_records::cuda_133().len(),
            inkling2_attn_records::cuda_133().len()
                + inkling2_ops_records::cuda_133().len()
                + inkling2_dspark_records::cuda_133().len()
                + inkling2_experts_records::cuda_133().len()
        );
    }
}

/// Upstream: `exl3_finish_records.zig`.
pub mod exl3_finish_records {
    use super::*;

    /// Upstream: `exl3_finish_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 1] {
        [CudaRecord {
            launch: CudaLaunch {
                name: "exl3_experts tf_exl3_plan_finish_after",
                symbol: "tf_exl3_plan_finish_after",
                image: "exl3_experts",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::default()
            }; SMS.len()],
            ..CudaRecord::default()
        }]
    }
}

/// Upstream: `roce_sum_records.zig`.
pub mod roce_sum_records {
    use super::*;

    /// Upstream: `roce_sum_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 1] {
        [CudaRecord {
            launch: CudaLaunch {
                name: "Flash Next TP2 roce_sum_f32",
                symbol: "roce_sum_f32",
                image: "roce_gather",
                threads: 512,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        }]
    }
}

/// Upstream: `glm_decode_records.zig`.
pub mod glm_decode_records {
    use super::*;

    /// Upstream: `glm_decode_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 2] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "GLM decode roce_gather_post",
                    symbol: "roce_gather_post",
                    image: "roce_gather",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "GLM decode separate shared slot",
                    symbol: "tf_glm_combine_shared",
                    image: "glm_glue",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 44,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `qwen_decode_w2_records.zig`.
pub mod qwen_decode_w2_records {
    use super::*;

    /// Upstream: `qwen_decode_w2_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 1] {
        [CudaRecord {
            launch: CudaLaunch {
                name: "tf_q35_attn_rows8_w2_whole",
                symbol: "tf_q35_attn_rows8_w2_whole",
                image: "qwen35_kv8",
                threads: 128,
                min_sm: 120,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 47360,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 47360,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        }]
    }
}

/// Upstream: `qwen_merge_wide_records.zig`.
pub mod qwen_merge_wide_records {
    use super::*;

    /// Upstream: `qwen_merge_wide_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 1] {
        [CudaRecord {
            launch: CudaLaunch {
                name: "qwen35 tf_q35_attn_merge_wide",
                symbol: "tf_q35_attn_merge_wide",
                image: "qwen35",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        }]
    }
}

/// Upstream: `nemotron_draw_records.zig`.
pub mod nemotron_draw_records {
    use super::*;

    /// Upstream: `nemotron_draw_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 4] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "cuda sample tf_draw_ids_rows",
                    symbol: "tf_draw_ids_rows",
                    image: "sample",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 64,
                    static_: 19504,
                    bound: 1024,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_nemo_gather_rows",
                    symbol: "tf_nemo_gather_rows",
                    image: "nemotron_ops",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_nemo_gather_last",
                    symbol: "tf_nemo_gather_last",
                    image: "nemotron_ops",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemotron_ops tf_nemo_scatter_rows",
                    symbol: "tf_nemo_scatter_rows",
                    image: "nemotron_ops",
                    threads: 32,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

#[cfg(test)]
mod later_tests {
    use super::*;

    /// The second batch of family tables compiles and holds its records.
    #[test]
    fn the_later_family_tables_are_whole() {
        assert_eq!(exl3_finish_records::cuda().len(), 1);
        assert_eq!(roce_sum_records::records().len(), 1);
        assert_eq!(glm_decode_records::records().len(), 2);
        assert_eq!(qwen_decode_w2_records::records().len(), 1);
        assert_eq!(qwen_merge_wide_records::records().len(), 1);
        assert_eq!(nemotron_draw_records::records().len(), 4);
    }
}

/// Upstream: `glm_l2pf_pending.zig`.
pub mod glm_l2pf_pending {
    use super::*;

    /// Upstream: `glm_l2pf_pending.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 2] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "l2pf _ZN6tfl2pf15segments_kernelILb1EEEvPKlij",
                    symbol: "_ZN6tfl2pf15segments_kernelILb1EEEvPKlij",
                    image: "l2pf",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "l2pace _ZN12dsv41_l2pace12paced_kernelEPKlijmm",
                    symbol: "_ZN12dsv41_l2pace12paced_kernelEPKlijmm",
                    image: "l2pace",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 23,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 23,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `moss_image_encoder_records.zig`.
pub mod moss_image_encoder_records {
    use super::*;

    /// Upstream: `moss_image_encoder_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 9] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_norm",
                    symbol: "tf_me_norm",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 27,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_head",
                    symbol: "tf_me_head",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_attention",
                    symbol: "tf_me_attention",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_gate",
                    symbol: "tf_me_gate",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_silu_mul",
                    symbol: "tf_me_silu_mul",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_conv",
                    symbol: "tf_me_conv",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_gdn_prep",
                    symbol: "tf_me_gdn_prep",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_gdn",
                    symbol: "tf_me_gdn",
                    image: "moss_image_encoder",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 255,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "moss image encoder tf_me_gated_norm",
                    symbol: "tf_me_gated_norm",
                    image: "moss_image_encoder",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `spark_cuda_records.zig`.
pub mod spark_cuda_records {
    use super::*;

    /// Upstream: `spark_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 4] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_head_gate_rows",
                    symbol: "tf_head_gate_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 25,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_head_gate_rows, 16 rows or fewer",
                    symbol: "tf_head_gate_rows",
                    image: "act_rows",
                    threads: 64,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 25,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_gelu_erf_rows",
                    symbol: "tf_gelu_erf_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_gelu_erf_rows, 16 rows or fewer",
                    symbol: "tf_gelu_erf_rows",
                    image: "act_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `glm_kv_pending.zig`.
pub mod glm_kv_pending {
    use super::*;

    /// Upstream: `glm_kv_pending.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 3] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "glm_glue tf_glm_lat_write_fp8",
                    symbol: "tf_glm_lat_write_fp8",
                    image: "glm_glue",
                    threads: 512,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 28,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 64,
                        bound: 512,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "glm_glue tf_glm_chunks_16_fp8",
                    symbol: "tf_glm_chunks_16_fp8",
                    image: "glm_glue",
                    threads: 256,
                    min_sm: 80,
                    dynamic: 83328,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "glm_glue tf_glm_chunks_32_fp8",
                    symbol: "tf_glm_chunks_32_fp8",
                    image: "glm_glue",
                    threads: 256,
                    min_sm: 80,
                    dynamic: 101120,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 130,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 130,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `ricursive_attn_records.zig`.
pub mod ricursive_attn_records {
    use super::*;

    /// Upstream: `ricursive_attn_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 2] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "window attention wattn_kernel<128, 8, 2, 8>",
                    symbol: "_ZN16tf_window_prompt12wattn_kernelILi128ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifii",
                    image: "window_attention",
                    threads: 256,
                    dynamic: 65536,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "window attention tf_window_prompt_h2_pg",
                    symbol: "tf_window_prompt_h2_pg",
                    image: "window_attention",
                    threads: 256,
                    dynamic: 65536,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `qwen_int8_tiles_records.zig`.
pub mod qwen_int8_tiles_records {
    use super::*;

    /// Upstream: `qwen_int8_tiles_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 0] {
        []
    }
}

/// Upstream: `gemma_cuda_records.zig`.
pub mod gemma_cuda_records {
    use super::*;

    /// Upstream: `gemma_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 12] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_g4_qkv",
                    symbol: "tf_vit_g4_qkv",
                    image: "vit",
                    threads: 32,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 384,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 384,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 27,
                        static_: 384,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 384,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 384,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_g4_gelu_mul",
                    symbol: "tf_vit_g4_gelu_mul",
                    image: "vit",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 13,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 13,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 13,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_g4_pool",
                    symbol: "tf_vit_g4_pool",
                    image: "vit",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "tree_round tf_round_pick_ids",
                    symbol: "tf_round_pick_ids",
                    image: "tree_round",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 10,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_layer_norm_wide",
                    symbol: "tf_vit_layer_norm_wide",
                    image: "vit",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 80,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_geglu_rows 256 threads",
                    symbol: "tf_geglu_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_geglu_rows 128 threads",
                    symbol: "tf_geglu_rows",
                    image: "act_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 33,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_swiglu_rows_round 256 threads",
                    symbol: "tf_swiglu_rows_round",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 34,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_swiglu_rows_round 128 threads",
                    symbol: "tf_swiglu_rows_round",
                    image: "act_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 34,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_softcap_rows 256 threads",
                    symbol: "tf_softcap_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_softcap_rows 128 threads",
                    symbol: "tf_softcap_rows",
                    image: "act_rows",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "gemma4_ple tf_gemma4_ple_rows",
                    symbol: "tf_gemma4_ple_rows",
                    image: "gemma4_ple",
                    threads: 64,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 8,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 8,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 8,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 8,
                        bound: 64,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 8,
                        bound: 64,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `hy4_engram_fp8_records.zig`.
pub mod hy4_engram_fp8_records {
    use super::*;

    /// Upstream: `hy4_engram_fp8_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 3] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "hy4_engram_fp8 hy4_engram_fp8_embed",
                    symbol: "hy4_engram_fp8_embed",
                    image: "hy4_engram_fp8",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 25,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 21,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 21,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "hy4_engram_fp8 hy4_engram_fp8_bias",
                    symbol: "hy4_engram_fp8_bias",
                    image: "hy4_engram_fp8",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 18,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "hy4_engram_fp8 hy4_engram_fp8_gate",
                    symbol: "hy4_engram_fp8_gate",
                    image: "hy4_engram_fp8",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 62,
                        static_: 340,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 340,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 62,
                        static_: 340,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 340,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 340,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `ricursive_cuda_records.zig`.
pub mod ricursive_cuda_records {
    use super::*;

    /// Upstream: `ricursive_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 4] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive tf_rc_embed",
                    symbol: "tf_rc_embed",
                    image: "ricursive",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive tf_rc_add_norm",
                    symbol: "tf_rc_add_norm",
                    image: "ricursive",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive tf_rc_gate",
                    symbol: "tf_rc_gate",
                    image: "ricursive",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive tf_rc_silu_clamp",
                    symbol: "tf_rc_silu_clamp",
                    image: "ricursive",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `ricursive_prep_records.zig`.
pub mod ricursive_prep_records {
    use super::*;

    /// Upstream: `ricursive_prep_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 2] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_prep tf_rc_prep",
                    symbol: "tf_rc_prep",
                    image: "ricursive_prep",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_prep tf_rc_prep_rows",
                    symbol: "tf_rc_prep_rows",
                    image: "ricursive_prep",
                    threads: 256,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
        ]
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    /// The latest batch of family tables compiles and holds its records.
    #[test]
    fn the_latest_family_tables_are_whole() {
        assert_eq!(glm_l2pf_pending::records().len(), 2);
        assert_eq!(moss_image_encoder_records::records().len(), 9);
        assert_eq!(glm_kv_pending::records().len(), 3);
        assert_eq!(ricursive_attn_records::cuda().len(), 2);
        assert_eq!(qwen_int8_tiles_records::records().len(), 0);
        assert_eq!(hy4_engram_fp8_records::cuda().len(), 3);
        assert_eq!(ricursive_cuda_records::cuda().len(), 4);
        assert_eq!(ricursive_prep_records::cuda().len(), 2);
    }
}

/// Upstream: `qwen4_moe_records.zig`.
pub mod qwen4_moe_records {
    use super::*;

    /// Upstream: `qwen4_moe_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 0] {
        []
    }
}

/// Upstream: `nemotron_prompt_records.zig`.
pub mod nemotron_prompt_records {
    use super::*;

    /// Upstream: `nemotron_prompt_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "router tf_nemo_router_tiles",
                    symbol: "tf_nemo_router_tiles",
                    image: "nemotron_route",
                    threads: 256,
                    dynamic: 40960,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 181,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 184,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 184,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 177,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 177,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "latent tf_super_combine_sums",
                    symbol: "tf_super_combine_sums",
                    image: "nemotron_latent",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "latent tf_super_moe_out_sums",
                    symbol: "tf_super_moe_out_sums",
                    image: "nemotron_latent",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ck tf_ck4_up_nvfp4_prompt",
                    symbol: "tf_ck4_up_nvfp4_prompt",
                    image: "ck_experts",
                    threads: 256,
                    min_sm: 120,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 46080,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 88,
                        static_: 46080,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 94,
                        static_: 46080,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 46080,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 114,
                        static_: 46080,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ck tf_ck4_down_f32_prompt",
                    symbol: "tf_ck4_down_f32_prompt",
                    image: "ck_experts",
                    threads: 256,
                    min_sm: 120,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 80,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 128,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ck tf_ck4_down_sum_prompt",
                    symbol: "tf_ck4_down_sum_prompt",
                    image: "ck_experts",
                    threads: 256,
                    min_sm: 120,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 164,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 222,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 222,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ck tf_ck8_128",
                    symbol: "tf_ck8_128",
                    image: "ck_lane",
                    threads: 256,
                    min_sm: 89,
                    dynamic: 49152,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 122,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ck tf_ck8_128c cluster of 8",
                    symbol: "tf_ck8_128c",
                    image: "ck_lane",
                    threads: 256,
                    cluster: 8,
                    min_sm: 90,
                    dynamic: 65536,
                    opt_in: true,
                },
                usage: [
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 58,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 104,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 104,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `nemotron_prompt_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 2] {
        [
            Override {
                name: "ck tf_ck4_down_f32_prompt",
                usage: [
                    Usage {
                        regs: 80,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 90,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
            Override {
                name: "ck tf_ck4_down_sum_prompt",
                usage: [
                    Usage {
                        regs: 164,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 164,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 224,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 224,
                        static_: 36864,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
            },
        ]
    }
}

/// Upstream: `flashnext_pages_pending.zig`.
pub mod flashnext_pages_pending {
    use super::*;

    /// Upstream: `flashnext_pages_pending.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_prep_paged",
                    symbol: "fn_attn_prep_paged",
                    image: "flashnext_attn",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_prep_media_paged",
                    symbol: "fn_attn_prep_media_paged",
                    image: "flashnext_attn",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 30,
                        static_: 128,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_qsa_pool_paged",
                    symbol: "fn_qsa_pool_paged",
                    image: "flashnext_attn",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_qsa_pool_media_paged",
                    symbol: "fn_qsa_pool_media_paged",
                    image: "flashnext_attn",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 1152,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_qsa_scores_paged",
                    symbol: "fn_qsa_scores_paged",
                    image: "flashnext_attn",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 215,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 216,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 216,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 218,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 218,
                        static_: 16384,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_chunks_ahead_paged",
                    symbol: "fn_attn_chunks_ahead_paged",
                    image: "flashnext_attn",
                    threads: 128,
                    dynamic: 77312,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 76,
                        static_: 1280,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 1280,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 1280,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 73,
                        static_: 1280,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 73,
                        static_: 1280,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_chunks_one_paged",
                    symbol: "fn_attn_chunks_one_paged",
                    image: "flashnext_attn",
                    threads: 128,
                    dynamic: 26624,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 72,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 72,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "flashnext_attn fn_attn_fused_paged",
                    symbol: "fn_attn_fused_paged",
                    image: "flashnext_attn",
                    threads: 128,
                    dynamic: 26624,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 118,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 123,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 123,
                        static_: 896,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `qwen_prompt_coop_records.zig`.
pub mod qwen_prompt_coop_records {
    use super::*;

    /// Upstream: `qwen_prompt_coop_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 0] {
        []
    }
}

/// Upstream: `nemo_audio_cuda_records.zig`.
pub mod nemo_audio_cuda_records {
    use super::*;

    /// Upstream: `nemo_audio_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_mel",
                    symbol: "tf_nemo_mel",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 34,
                        static_: 2628,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 2628,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 42,
                        static_: 2628,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 2628,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 2628,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_norm",
                    symbol: "tf_nemo_norm",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 1024,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_qk",
                    symbol: "tf_nemo_qk",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_attn64",
                    symbol: "tf_nemo_attn64",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 52,
                        static_: 43264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 53,
                        static_: 43264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 53,
                        static_: 43264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 69,
                        static_: 43264,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 69,
                        static_: 43264,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_taps",
                    symbol: "tf_nemo_taps",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_relu",
                    symbol: "tf_nemo_relu",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 8,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_preds",
                    symbol: "tf_nemo_preds",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 29,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "nemo_audio tf_nemo_fuse",
                    symbol: "tf_nemo_fuse",
                    image: "nemo_audio",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `qwen3_asr_cuda_records.zig`.
pub mod qwen3_asr_cuda_records {
    use super::*;

    /// Upstream: `qwen3_asr_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 3] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_conv_cols (Qwen3-ASR)",
                    symbol: "tf_vit_conv_cols",
                    image: "vit",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 22,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit tf_vit_conv_flatten (Qwen3-ASR)",
                    symbol: "tf_vit_conv_flatten",
                    image: "vit",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "vit vision_kernel<64, 8> (Qwen3-ASR)",
                    symbol: "_ZN20tf_prefill_attention13vision_kernelILi64ELi8EEEvPK13__nv_bfloat16PS1_iif",
                    image: "prefill_attention",
                    threads: 256,
                    dynamic: 36864,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 132,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 132,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 132,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 120,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 120,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `qwen3_asr_cuda_records.zig` `pub const cuda_132`.
    pub fn cuda_132() -> [Override; 1] {
        [Override {
            name: "vit vision_kernel<64, 8> (Qwen3-ASR)",
            usage: [
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        }]
    }
}

/// Upstream: `ricursive_tp2_records.zig`.
pub mod ricursive_tp2_records {
    use super::*;

    /// Upstream: `ricursive_tp2_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_embed",
                    symbol: "tf_rtp2_embed",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 24,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_lerp",
                    symbol: "tf_rtp2_lerp",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_gate",
                    symbol: "tf_rtp2_gate",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 15,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 14,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_swiglu",
                    symbol: "tf_rtp2_swiglu",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 17,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_norm_add",
                    symbol: "tf_rtp2_norm_add",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 34,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_rank_sum",
                    symbol: "tf_rtp2_rank_sum",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 36,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_heads",
                    symbol: "tf_rtp2_heads",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "ricursive_tp2 tf_rtp2_taps",
                    symbol: "tf_rtp2_taps",
                    image: "ricursive_tp2",
                    threads: 256,
                    min_sm: 121,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 20,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `dory_cuda_records.zig`.
pub mod dory_cuda_records {
    use super::*;

    /// Upstream: `dory_cuda_records.zig` `pub const cuda`.
    pub fn cuda() -> [CudaRecord; 9] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_l2_rows",
                    symbol: "tf_l2_rows",
                    image: "norms",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 48,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 48,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 64,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "norms tf_slerp_rows",
                    symbol: "tf_slerp_rows",
                    image: "norms",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 113,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qk_rows tf_qk_rows_l2 at dim 256",
                    symbol: "tf_qk_rows_l2",
                    image: "qk_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 30,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_gate_l2_rows",
                    symbol: "tf_gate_l2_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 107,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 109,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 109,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 109,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 109,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "act_rows tf_swiglu_l2_rows",
                    symbol: "tf_swiglu_l2_rows",
                    image: "act_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 109,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 118,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 121,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 121,
                        static_: 32,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "dense rows tf_dense_rows_scaled_1",
                    symbol: "tf_dense_rows_scaled_1",
                    image: "dense_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "dense rows tf_dense_rows_scaled_4",
                    symbol: "tf_dense_rows_scaled_4",
                    image: "dense_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 38,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 45,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 45,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "dense rows tf_dense_rows_scaled_16",
                    symbol: "tf_dense_rows_scaled_16",
                    image: "dense_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 79,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 98,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "dense rows tf_dense_rows_scaled_32",
                    symbol: "tf_dense_rows_scaled_32",
                    image: "dense_rows",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 127,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 180,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `mla_cuda_records.zig`.
pub mod mla_cuda_records {
    use super::*;

    /// Upstream: `mla_cuda_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 10] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_chunks_r16",
                    symbol: "tf_mla_chunks_r16",
                    image: "mla",
                    threads: 256,
                    min_sm: 80,
                    dynamic: 93568,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 76,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 126,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_chunks_split_r16",
                    symbol: "tf_mla_chunks_split_r16",
                    image: "mla",
                    threads: 256,
                    min_sm: 80,
                    dynamic: 93568,
                    opt_in: true,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 74,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 79,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 119,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 119,
                        static_: 0,
                        bound: 256,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_merge_part",
                    symbol: "tf_mla_merge_part",
                    image: "mla",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 30,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 32,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_absorb_q_128",
                    symbol: "tf_mla_absorb_q_128",
                    image: "mla",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 56,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_absorb_q_192",
                    symbol: "tf_mla_absorb_q_192",
                    image: "mla",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [Usage {
                    regs: 72,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                }; SMS.len()],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_expand_v_128",
                    symbol: "tf_mla_expand_v_128",
                    image: "mla",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 96,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_rope",
                    symbol: "tf_mla_rope",
                    image: "mla",
                    threads: 32,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 26,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 22,
                        static_: 0,
                        bound: 32,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_gate",
                    symbol: "tf_mla_gate",
                    image: "mla",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 16,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 12,
                        static_: 0,
                        bound: 0,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_expand_v_256",
                    symbol: "tf_mla_expand_v_256",
                    image: "mla",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 96,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 96,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 95,
                        static_: 128,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "mla tf_mla_merge_sink",
                    symbol: "tf_mla_merge_sink",
                    image: "mla",
                    threads: 128,
                    min_sm: 80,
                    ..CudaLaunch::default()
                },
                usage: [
                    Usage {
                        regs: 31,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 39,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                    Usage {
                        regs: 40,
                        static_: 0,
                        bound: 128,
                        ..Usage::default()
                    },
                ],
                ..CudaRecord::default()
            },
        ]
    }
}

/// Upstream: `penalty_sampling_records.zig`.
pub mod penalty_sampling_records {
    use super::*;

    /// Upstream: `penalty_sampling_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 1] {
        [CudaRecord {
            launch: CudaLaunch {
                name: "sample tf_penalize_rows",
                symbol: "tf_penalize_rows",
                image: "sample",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        }]
    }
}

/// Upstream: `qwen_prompt_split_records.zig`.
pub mod qwen_prompt_split_records {
    use super::*;

    /// Upstream: `qwen_prompt_split_records.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 0] {
        []
    }
}

/// Upstream: `exl3_prompt_pending.zig`.
pub mod exl3_prompt_pending {
    use super::*;

    /// Upstream: `exl3_prompt_pending.zig` `pub const records`.
    pub fn records() -> [CudaRecord; 10] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_gu",
                    symbol: "tf_exl3_prompt_gu",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_down",
                    symbol: "tf_exl3_prompt_down",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_gu_k6",
                    symbol: "tf_exl3_prompt_gu_k6",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_down_k6",
                    symbol: "tf_exl3_prompt_down_k6",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_gu_m4",
                    symbol: "tf_exl3_prompt_gu_m4",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_down_m4",
                    symbol: "tf_exl3_prompt_down_m4",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_gu_m6",
                    symbol: "tf_exl3_prompt_gu_m6",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_down_m6",
                    symbol: "tf_exl3_prompt_down_m6",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_gu_m8",
                    symbol: "tf_exl3_prompt_gu_m8",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "exl3_experts tf_exl3_prompt_down_m8",
                    symbol: "tf_exl3_prompt_down_m8",
                    image: "exl3_experts",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: NONE,
                ..CudaRecord::default()
            },
        ]
    }
}

#[cfg(test)]
mod batch_qwen4_moe_records {
    use super::*;

    #[test]
    fn the_batch_tables_are_whole() {
        assert_eq!(qwen4_moe_records::cuda().len(), 0);
        assert_eq!(nemotron_prompt_records::cuda().len(), 8);
        assert_eq!(nemotron_prompt_records::cuda_132().len(), 2);
        assert_eq!(flashnext_pages_pending::records().len(), 8);
        assert_eq!(qwen_prompt_coop_records::records().len(), 0);
        assert_eq!(nemo_audio_cuda_records::cuda().len(), 8);
        assert_eq!(qwen3_asr_cuda_records::cuda().len(), 3);
        assert_eq!(qwen3_asr_cuda_records::cuda_132().len(), 1);
        assert_eq!(ricursive_tp2_records::cuda().len(), 8);
        assert_eq!(dory_cuda_records::cuda().len(), 9);
        assert_eq!(mla_cuda_records::records().len(), 10);
        assert_eq!(penalty_sampling_records::records().len(), 1);
        assert_eq!(qwen_prompt_split_records::records().len(), 0);
        assert_eq!(exl3_prompt_pending::records().len(), 10);
    }
}
