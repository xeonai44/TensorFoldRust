//! The later nvcc releases' usage records for the CUDA launches, by release
//! (registry.zig's `cuda_sets`).
//!
//! Port of `registry_cuda_sets.zig`. The sets borrow static tables, so each
//! release's records live in a `LazyLock`.

use std::sync::LazyLock;

use super::limits::{Nvcc, Usage, SMS};
use super::registry::CudaSet;
use super::registry_shared_attention::Override;

/// 13.2's records: the shared tables, the inline overrides, then the joined ones.
///
/// Upstream: `registry_cuda_sets.zig:8  cuda_sets` (first set).
static SET_132: LazyLock<Vec<Override>> = LazyLock::new(|| {
    let mut out = super::registry_shared_attention::nvcc132().to_vec();
    out.extend_from_slice(&super::registry_zonos3::cuda_132());
    out.extend_from_slice(&super::registry_sparse_index::nvcc132());
    out.extend_from_slice(&[
        Override {
            name: "window_pages tf_wrows_merge_512_pg",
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
        },
        Override {
            name: "moe tf_moe_topk_sigmoid_score_warp",
            usage: [
                Usage {
                    regs: 219,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 219,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 219,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 203,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 203,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "norms tf_rms_rows",
            usage: [
                Usage {
                    regs: 32,
                    static_: 132,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 132,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 132,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 132,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 132,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "lane_gemv",
            usage: [
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 58,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 58,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 66,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 66,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "lane_gemv split-K",
            usage: [
                Usage {
                    regs: 62,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "prompt16 FP8",
            usage: [
                Usage {
                    regs: 243,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf FP4 fp32 out 32-row tile, cluster of 8",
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
                    regs: 61,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf MXFP8 64-row tile, fused slices",
            usage: [
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf FP8 fp32 out 64-row tile, fused slices",
            usage: [
                Usage {
                    regs: 179,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 179,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 179,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf MXFP8 fp32 out 64-row tile, fused slices",
            usage: [
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf FP8G fp32 out 32-row tile, cluster of 8",
            usage: [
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
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 57,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 57,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf FP8G fp32 out 64-row tile, fused slices",
            usage: [
                Usage {
                    regs: 196,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmmf BF16 fp32 out 64-row tile, fused slices",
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
                    regs: 140,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_gdn flashnext_gdn_chain",
            usage: [
                Usage {
                    regs: 51,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_attn fn_attn_chunks",
            usage: [Usage {
                regs: 72,
                static_: 640,
                bound: 128,
                ..Usage::default()
            }; SMS.len()],
        },
        Override {
            name: "flashnext_attn fn_attn_chunks_ahead",
            usage: [
                Usage {
                    regs: 70,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 70,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 70,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_attn fn_attn_merge",
            usage: [
                Usage {
                    regs: 26,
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
                    regs: 23,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_batch fn_gdn_front",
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
                    regs: 30,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_down",
            usage: [
                Usage {
                    regs: 56,
                    static_: 64,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 64,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 64,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 64,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 64,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_normalize",
            usage: [
                Usage {
                    regs: 32,
                    static_: 16,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_reduce_act",
            usage: [
                Usage {
                    regs: 32,
                    static_: 4096,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 63,
                    static_: 4096,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 63,
                    static_: 4096,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 4096,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 4096,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_upmix",
            usage: [
                Usage {
                    regs: 69,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_writeback0",
            usage: [
                Usage {
                    regs: 30,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_writeback_moe",
            usage: [
                Usage {
                    regs: 32,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 256,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_ple_conv",
            usage: [
                Usage {
                    regs: 23,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_ple_gate",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_attn fn_qsa_pool",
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
                    regs: 39,
                    static_: 1152,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 1152,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_batch fn_qsa_select",
            usage: [
                Usage {
                    regs: 32,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 50,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 50,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "route_rows tf_route_logits",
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
                    regs: 35,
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
        },
        Override {
            name: "route_rows tf_route_logits_few",
            usage: [
                Usage {
                    regs: 31,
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
        },
        Override {
            name: "qwen_vision tf_qv_qkv_rope",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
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
        },
        Override {
            name: "qwen_vision tf_qv_attention64",
            usage: [
                Usage {
                    regs: 164,
                    static_: 16384,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16384,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16384,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16384,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16384,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_2_2_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_4_2_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_6_2_4",
            usage: [
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 159,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 159,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_8_2_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_3_2_4",
            usage: [
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_5_2_4",
            usage: [
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 157,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 157,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_13_2_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_2_1_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_4_1_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_6_1_4",
            usage: [
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_8_1_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_14_1_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_2_0_4",
            usage: [
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_4_0_4",
            usage: [
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_6_0_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_8_0_4",
            usage: [
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_14_0_4",
            usage: [
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_16_0_4",
            usage: [
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 125,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 125,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_2_2_8",
            usage: [
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_4_2_8",
            usage: [
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_8_2_8",
            usage: [
                Usage {
                    regs: 199,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_10_2_8",
            usage: [
                Usage {
                    regs: 178,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 178,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 178,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_12_2_8",
            usage: [
                Usage {
                    regs: 181,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 181,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 181,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_14_2_8",
            usage: [
                Usage {
                    regs: 225,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 225,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 225,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_16_2_8",
            usage: [
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_7_2_8",
            usage: [
                Usage {
                    regs: 179,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 179,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 179,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 236,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 236,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_9_2_8",
            usage: [
                Usage {
                    regs: 176,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 177,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 177,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 224,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 224,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_11_2_8",
            usage: [
                Usage {
                    regs: 181,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 181,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 181,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_13_2_8",
            usage: [
                Usage {
                    regs: 216,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 216,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 216,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_2_1_8",
            usage: [
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_4_1_8",
            usage: [
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_8_1_8",
            usage: [
                Usage {
                    regs: 233,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 233,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 233,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_10_1_8",
            usage: [
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_12_1_8",
            usage: [
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_16_1_8",
            usage: [
                Usage {
                    regs: 220,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 220,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 220,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_2_0_8",
            usage: [
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_4_0_8",
            usage: [
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_6_0_8",
            usage: [
                Usage {
                    regs: 174,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 174,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 174,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_8_0_8",
            usage: [
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_10_0_8",
            usage: [
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_12_0_8",
            usage: [
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_14_0_8",
            usage: [
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_linear_16_0_8",
            usage: [
                Usage {
                    regs: 220,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "experts3 decode down",
            usage: [
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 194,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 194,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "experts3_prefill pair",
            usage: [
                Usage {
                    regs: 179,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 179,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 179,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "experts3 tf_experts3_widen",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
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
        },
        Override {
            name: "exl3_experts tf_exl3_down_combine",
            usage: [
                Usage {
                    regs: 32,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_plan_rotate",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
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
            ],
        },
        Override {
            name: "exl3_candidate tf_exl3_tc_1",
            usage: [
                Usage {
                    regs: 128,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_candidate tf_exl3_prompt_1",
            usage: [
                Usage {
                    regs: 80,
                    static_: 32768,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 32768,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 32768,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 32768,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 32768,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_candidate tf_exl3_rotate_f",
            usage: [
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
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
        },
        Override {
            name: "h3 h3_attention",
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
                    regs: 208,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 208,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "h3 h3_topk",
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
        },
        Override {
            name: "drama3 d3_gemv",
            usage: [
                Usage {
                    regs: 54,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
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
            ],
        },
        Override {
            name: "drama3 d3_conv_silu",
            usage: [
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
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
        },
        Override {
            name: "drama3 d3_qk_rope",
            usage: [
                Usage {
                    regs: 28,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "drama3 d3_sample_main",
            usage: [
                Usage {
                    regs: 31,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "drama3 d3_sample_code_fast",
            usage: [Usage {
                regs: 25,
                static_: 3616,
                bound: 1024,
                ..Usage::default()
            }; SMS.len()],
        },
        Override {
            name: "drama3_codec c_vq_encode",
            usage: [
                Usage {
                    regs: 31,
                    static_: 424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 424,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "drama3_codec c_attn",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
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
        },
        Override {
            name: "drama3_codec c_snake",
            usage: [
                Usage {
                    regs: 21,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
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
        },
        Override {
            name: "drama3_fp8 decode gate-up",
            usage: [
                Usage {
                    regs: 157,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 157,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 157,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 163,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 163,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "drama3_fp8 prompt gate-up",
            usage: [
                Usage {
                    regs: 199,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "latent tf_super_topk_few",
            usage: [
                Usage {
                    regs: 32,
                    static_: 4352,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 4352,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 4352,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 4352,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 4352,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ck tf_ck4_up_relu2_few",
            usage: [
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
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
            ],
        },
        Override {
            name: "mamba tf_nemo_scan",
            usage: [
                Usage {
                    regs: 138,
                    static_: 41088,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 144,
                    static_: 41088,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 144,
                    static_: 41088,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 41088,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 41088,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
    ]);
    out.extend_from_slice(&super::registry_joins::nvcc_132_after());
    out
});

/// 13.3's records: the one inline override, then the joined ones.
///
/// Upstream: `registry_cuda_sets.zig:89  cuda_sets` (second set).
static SET_133: LazyLock<Vec<Override>> = LazyLock::new(|| {
    let mut out = vec![Override {
        name: "flashnext_batch fn_qsa_select",
        usage: [
            Usage {
                regs: 32,
                static_: 1168,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 52,
                static_: 1168,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 52,
                static_: 1168,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 63,
                static_: 1168,
                bound: 1024,
                ..Usage::default()
            },
            Usage {
                regs: 63,
                static_: 1168,
                bound: 1024,
                ..Usage::default()
            },
        ],
    }];
    out.extend_from_slice(&super::registry_joins::nvcc_133_after());
    out
});

/// 13.4's records: mHC's overrides.
///
/// Upstream: `registry_joins.zig:67  cuda_sets_after`.
static SET_134: LazyLock<[Override; 5]> =
    LazyLock::new(super::registry_extra::mhc_cuda_records::cuda_134);

/// The sets, rising by release.
static SETS: LazyLock<Vec<CudaSet<'static>>> = LazyLock::new(|| {
    vec![
        CudaSet {
            release: Nvcc {
                major: 13,
                minor: 2,
            },
            usage: SET_132.as_slice(),
        },
        CudaSet {
            release: Nvcc {
                major: 13,
                minor: 3,
            },
            usage: SET_133.as_slice(),
        },
        CudaSet {
            release: Nvcc {
                major: 13,
                minor: 4,
            },
            usage: SET_134.as_slice(),
        },
    ]
});

/// The later releases' sets, rising by release; a tree's images are checked
/// against the newest at or below their own.
///
/// Upstream: `registry_cuda_sets.zig:8  pub const cuda_sets`.
pub fn cuda_sets() -> &'static [CudaSet<'static>] {
    &SETS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::registry::{newer, CUDA_RELEASE};

    /// Upstream: `registry_sets_test.zig:16  test "each later nvcc's set
    /// rises by release..."`. Its per-override check runs
    /// `registry.all_cuda` (unported); this pins the rising releases.
    #[test]
    fn each_later_set_rises_by_release() {
        let mut below = CUDA_RELEASE;
        for s in cuda_sets() {
            assert!(newer(s.release, below));
            below = s.release;
        }
        assert_eq!(cuda_sets().len(), 3);
    }

    /// Upstream: `registry_sets_test.zig:44  test "mHC receipts..."`. The
    /// record comes from the mHC table rather than `all_cuda` (unported).
    #[test]
    fn the_mhc_receipts_keep_13_0_and_take_13_4() {
        let route = *super::super::registry_extra::mhc()
            .iter()
            .find(|r| r.launch.name == "qwen35_mhc route")
            .expect("the mHC route launch");
        let old = super::super::registry::usage_for(
            &route,
            Some(Nvcc {
                major: 13,
                minor: 0,
            }),
        );
        assert_eq!(old[3].regs, 39);
        assert_eq!(old[3].static_, 1068);
        for minor in 1..4 {
            assert_eq!(
                super::super::registry::usage_for(&route, Some(Nvcc { major: 13, minor })),
                crate::contract::registry_shared_attention::NONE
            );
        }
        let usage = super::super::registry::usage_for(
            &route,
            Some(Nvcc {
                major: 13,
                minor: 4,
            }),
        );
        assert_eq!(usage[3].regs, 39);
        assert_eq!(usage[3].static_, 1068);
        assert_eq!(
            usage,
            super::super::registry::usage_for(
                &route,
                Some(Nvcc {
                    major: 14,
                    minor: 0
                })
            )
        );
    }
}
