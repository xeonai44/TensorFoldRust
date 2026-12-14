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
