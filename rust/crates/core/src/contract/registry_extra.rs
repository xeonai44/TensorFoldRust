//! More CUDA launch records: sparse attention, Gemma 4, Spark2.5, mHC and
//! Nemotron's prompt tiles.
//!
//! Port of `sparse_attention_records.zig`, `gemma_cuda_records.zig`,
//! `spark_cuda_records.zig`, `mhc_cuda_records.zig` and
//! `nemotron_prompt_records.zig`. The tables are functions because Rust's
//! `Default` is not const.

use super::limits::{SMS, Usage};
use super::registry_shared_attention::{CudaRecord, NONE, Override};
use crate::contract::limits::CudaLaunch;

/// sparse_attention.cu's launch: rows over listed keys, a block a (row, key head), every SM (nvcc 13.0 and 13.2 alike).
///
/// Upstream: `sparse_attention_records.zig`.
pub fn sparse_attention() -> [CudaRecord; 1] {
    [CudaRecord {
        launch: CudaLaunch {
            name: "sparse attention tf_sparse_attention (up to 16 query heads a key head)",
            symbol: "tf_sparse_attention",
            image: "sparse_attention",
            threads: 128,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::default()
        },
        usage: [Usage {
            regs: 168,
            static_: 0,
            bound: 128,
            ..Usage::default()
        }; SMS.len()],
        ..CudaRecord::default()
    }]
}

/// Gemma 4's CUDA launch records: act_rows, embed_rows, qk_rows, the wide LayerNorm, picks to ids, gemma4_ple.
///
/// Upstream: `gemma_cuda_records.zig`.
pub fn gemma() -> [CudaRecord; 12] {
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

/// Spark2.5's CUDA launch records: act_rows' head gate and exact GELU, at each launcher's two block sizes.
///
/// Upstream: `spark_cuda_records.zig`.
pub fn spark() -> [CudaRecord; 4] {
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

/// mHC launches; nvcc 13.0 resources live in measurements/main_130.zig. Releases 13.1 through 13.3 remain pending.
///
/// Upstream: `mhc_cuda_records.zig`.
pub fn mhc() -> [CudaRecord; 4] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "qwen35_mhc enter",
                symbol: "qwen35_mhc_enter",
                image: "qwen35_mhc",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "qwen35_mhc route",
                symbol: "qwen35_mhc_route",
                image: "qwen35_mhc",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "qwen35_mhc merge",
                symbol: "qwen35_mhc_merge",
                image: "qwen35_mhc",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "qwen35_mhc leave",
                symbol: "qwen35_mhc_leave",
                image: "qwen35_mhc",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
    ]
}

/// The later releases' usage.
///
/// Upstream: `mhc_cuda_records.zig`.
pub fn mhc_overrides() -> [Override; 5] {
    [
        Override {
            name: "qwen35 tf_q35_tap",
            usage: [
                Usage {
                    regs: 28,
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
            ],
        },
        Override {
            name: "qwen35_mhc enter",
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_mhc route",
            usage: [
                Usage {
                    regs: 40,
                    static_: 1068,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1068,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1068,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 1068,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 1068,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_mhc merge",
            usage: [
                Usage {
                    regs: 28,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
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
        },
        Override {
            name: "qwen35_mhc leave",
            usage: [
                Usage {
                    regs: 22,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// Nemotron's checkpoint prompt tiles, router tiles and share-sum glue launches' CUDA records.
///
/// Upstream: `nemotron_prompt_records.zig`.
pub fn nemotron_prompt() -> [CudaRecord; 8] {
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

/// The later releases' usage.
///
/// Upstream: `nemotron_prompt_records.zig`.
pub fn nemotron_prompt_overrides() -> [Override; 2] {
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

/// The sparse attention launch under its upstream file's name.
///
/// Upstream: `sparse_attention_records.zig`.
pub mod sparse_attention_records {
    use super::CudaRecord;

    /// Upstream: `sparse_attention_records.zig:4  pub const cuda`.
    pub fn cuda() -> [CudaRecord; 1] {
        super::sparse_attention()
    }
}

/// The mHC records under their upstream file's name.
///
/// Upstream: `mhc_cuda_records.zig`.
pub mod mhc_cuda_records {
    use super::{CudaRecord, Override, mhc, mhc_overrides};

    /// Upstream: `mhc_cuda_records.zig:5  pub const cuda`.
    pub fn cuda() -> [CudaRecord; 4] {
        mhc()
    }

    /// Upstream: `mhc_cuda_records.zig:11  pub const cuda_134`.
    pub fn cuda_134() -> [Override; 5] {
        mhc_overrides()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream walks run `registry.checkCuda` (unported); this one pins
    /// the tables and every override's base and difference.
    #[test]
    fn the_extra_records_are_whole() {
        assert_eq!(sparse_attention().len(), 1);
        assert_eq!(gemma().len(), 12);
        assert_eq!(spark().len(), 4);
        assert_eq!(mhc().len(), 4);
        assert_eq!(nemotron_prompt().len(), 8);
        let base_table = mhc();
        let mut matched = 0;
        for o in mhc_overrides() {
            // An override may name a launch another registry file records.
            if let Some(base) = base_table.iter().find(|r| r.launch.name == o.name) {
                matched += 1;
                assert_ne!(o.usage, base.usage);
            }
        }
        assert!(matched > 0);
        let base_table = nemotron_prompt();
        let mut matched = 0;
        for o in nemotron_prompt_overrides() {
            // An override may name a launch another registry file records.
            if let Some(base) = base_table.iter().find(|r| r.launch.name == o.name) {
                matched += 1;
                assert_ne!(o.usage, base.usage);
            }
        }
        assert!(matched > 0);
        assert!(sparse_attention()[0].launch.opt_in);
        assert_eq!(mhc()[0].usage, NONE);
    }
}
