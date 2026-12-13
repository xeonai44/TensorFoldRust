//! nvcc 13.0 resources from the five-SM audit; other compiler selections
//! remain unchanged.
//!
//! Port of `zig/src/core/contract/measurements/main_130.zig` (129 lines). The
//! table is a function because Rust's `Default` is not const.

use crate::contract::limits::{SMS, Usage};
use crate::contract::registry_shared_attention::Override;

/// The measured overrides.
///
/// Upstream: `main_130.zig:4  pub const records`.
pub fn records() -> [Override; 82] {
    [
        Override {
            name: "qwen35_loop sum",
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
        },
        Override {
            name: "qwen35_loop lora up",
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
        },
        Override {
            name: "qwen35_loop lora down",
            usage: [
                Usage {
                    regs: 27,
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
            ],
        },
        Override {
            name: "qwen35_loop mix",
            usage: [
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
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
            ],
        },
        Override {
            name: "qwen35_loop entry",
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
        },
        Override {
            name: "qwen35_loop down",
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
        },
        Override {
            name: "act_rows tf_gelu_erf_rows",
            usage: [
                Usage {
                    regs: 29,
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
        },
        Override {
            name: "act_rows tf_gelu_erf_rows, 16 rows or fewer",
            usage: [
                Usage {
                    regs: 29,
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
        },
        Override {
            name: "drama3 d3_router_compact",
            usage: [
                Usage {
                    regs: 19,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_attn fn_attn_chunks_lanes",
            usage: [
                Usage {
                    regs: 95,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 95,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 95,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 71,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 71,
                    static_: 768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_attn fn_attn_merge_lanes",
            usage: [
                Usage {
                    regs: 28,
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
        },
        Override {
            name: "flashnext_attn fn_qsa_scores_lanes",
            usage: [
                Usage {
                    regs: 219,
                    static_: 16384,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 215,
                    static_: 16384,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 215,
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
                    regs: 156,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_batch fn_gdn_front_log",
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
                    regs: 34,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_batch fn_gdn_fused",
            usage: [
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 384,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 384,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 384,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 384,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 384,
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
                    regs: 55,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_batch fn_qsa_select_lanes",
            usage: [
                Usage {
                    regs: 48,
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
                    regs: 55,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 1168,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_writeback_norm_moe",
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
                    regs: 70,
                    static_: 1296,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 70,
                    static_: 1296,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hcn fn_hcn_down2",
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
                    regs: 161,
                    static_: 0,
                    bound: 224,
                    ..Usage::default()
                },
                Usage {
                    regs: 161,
                    static_: 0,
                    bound: 224,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hcn fn_hcn_down3",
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
                    regs: 190,
                    static_: 0,
                    bound: 224,
                    ..Usage::default()
                },
                Usage {
                    regs: 190,
                    static_: 0,
                    bound: 224,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hcn fn_hcn_up3",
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
            name: "nvfp4_experts_tile tf_nvfp4_tile_down_f32",
            usage: [
                Usage {
                    regs: 123,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 123,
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
        },
        Override {
            name: "nvfp4_experts_tile tf_nvfp4_tile_swiglu",
            usage: [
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
        },
        Override {
            name: "qwen35 tf_q35_attn_partial",
            usage: [
                Usage {
                    regs: 203,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 203,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 203,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_partial_contiguous",
            usage: [
                Usage {
                    regs: 48,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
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
        },
        Override {
            name: "qwen35 tf_q35_attn_partial_legacy",
            usage: [
                Usage {
                    regs: 54,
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
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_partial_paged",
            usage: [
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
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_rows",
            usage: [
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_keep tf_q35k_compact",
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
            name: "qwen35_kv8 tf_q35_attn_partial8",
            usage: [
                Usage {
                    regs: 219,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 219,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 209,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 209,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_partial8_contiguous",
            usage: [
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
                    regs: 56,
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
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_partial8_legacy",
            usage: [
                Usage {
                    regs: 60,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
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
                    regs: 62,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_partial8_paged",
            usage: [
                Usage {
                    regs: 61,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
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
                    regs: 54,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_rows8",
            usage: [
                Usage {
                    regs: 255,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35k_compact8",
            usage: [
                Usage {
                    regs: 30,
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
        Override {
            name: "qwen4_gdn qwen4_gdn_chain",
            usage: [
                Usage {
                    regs: 51,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_gdn qwen4_gdn_chain_bad_nan",
            usage: [
                Usage {
                    regs: 51,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_gdn qwen4_gdn_chain_bad_repeat",
            usage: [
                Usage {
                    regs: 52,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 58,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 58,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_gdn qwen4_gdn_chain_bad_sums",
            usage: [
                Usage {
                    regs: 51,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 61,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_gdn qwen4_gdn_chain_bad_tail",
            usage: [
                Usage {
                    regs: 48,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 52,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 52,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 2060,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_hc q4_route",
            usage: [
                Usage {
                    regs: 31,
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
                Usage {
                    regs: 32,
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
            ],
        },
        Override {
            name: "qwen4_hc q4_route_bad_nan",
            usage: [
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
                Usage {
                    regs: 32,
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
            ],
        },
        Override {
            name: "qwen4_hc q4_route_bad_repeat",
            usage: [
                Usage {
                    regs: 31,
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
                Usage {
                    regs: 32,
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
            ],
        },
        Override {
            name: "qwen4_hc q4_route_bad_tail",
            usage: [
                Usage {
                    regs: 31,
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
        },
        Override {
            name: "qwen4_hc q4_route_bad_sums",
            usage: [
                Usage {
                    regs: 31,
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
            ],
        },
        Override {
            name: "qwen4_hc q4_mix",
            usage: [
                Usage {
                    regs: 29,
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
            name: "qwen4_hc q4_mix_bad_nan",
            usage: [
                Usage {
                    regs: 29,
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
            name: "qwen4_hc q4_mix_bad_repeat",
            usage: [
                Usage {
                    regs: 29,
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
            name: "qwen4_hc q4_mix_bad_tail",
            usage: [
                Usage {
                    regs: 29,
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
            name: "qwen4_hc q4_mix_bad_sums",
            usage: [
                Usage {
                    regs: 30,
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
            name: "qwen4_hc qwen4_dense_act",
            usage: [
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
        },
        Override {
            name: "qwen4_hc qwen4_dense_act_bad_nan",
            usage: [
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
        },
        Override {
            name: "qwen4_hc qwen4_dense_act_bad_repeat",
            usage: [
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
        },
        Override {
            name: "qwen4_hc qwen4_dense_act_bad_tail",
            usage: [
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
        },
        Override {
            name: "qwen4_hc qwen4_hc_activation",
            usage: [
                Usage {
                    regs: 15,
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
        },
        Override {
            name: "qwen4_hc qwen4_hc_activation_bad_nan",
            usage: [
                Usage {
                    regs: 15,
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
        },
        Override {
            name: "qwen4_hc qwen4_hc_activation_bad_repeat",
            usage: [
                Usage {
                    regs: 15,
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
        },
        Override {
            name: "qwen4_hc qwen4_hc_activation_bad_tail",
            usage: [
                Usage {
                    regs: 15,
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
        },
        Override {
            name: "qwen4_hc qwen4_hc_pointwise",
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
            name: "qwen4_hc qwen4_hc_pointwise_bad_nan",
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
            name: "qwen4_hc qwen4_hc_pointwise_bad_repeat",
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
            name: "qwen4_hc qwen4_hc_pointwise_bad_tail",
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
            name: "qwen4_ple qwen4_ple_conv",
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
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_conv_bad_nan",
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
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_conv_bad_repeat",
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
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_conv_bad_sums",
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
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_conv_bad_tail",
            usage: [
                Usage {
                    regs: 6,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 6,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 6,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_gate",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_gate_bad_nan",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_gate_bad_repeat",
            usage: [
                Usage {
                    regs: 31,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_gate_bad_sums",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_ple qwen4_ple_gate_bad_tail",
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
                    regs: 38,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_projection tf_qwen4_projection",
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
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_projection tf_qwen4_projection_bad_nan",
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
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_projection tf_qwen4_projection_bad_repeat",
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
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen4_projection tf_qwen4_projection_bad_sums",
            usage: [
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
            ],
        },
        Override {
            name: "qwen4_projection tf_qwen4_projection_bad_tail",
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
        },
        Override {
            name: "tf_q35_attn_rows8_mt2",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 36992,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 36992,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// One launch's nvcc 13.0 usage, by name.
///
/// Upstream: `main_130.zig:91  pub fn lookup`.
pub fn lookup(name: &str) -> Option<[Usage; SMS.len()]> {
    records().iter().find(|r| r.name == name).map(|r| r.usage)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's two walks need the registry's `all_cuda`/`usageFor`
    /// (unported); this one pins the names' uniqueness and the lookup.
    #[test]
    fn the_receipts_are_unique_and_found_by_name() {
        let records = records();
        assert_eq!(records.len(), 82);
        for (i, r) in records.iter().enumerate() {
            assert!(records[..i].iter().all(|p| p.name != r.name));
        }
        assert!(lookup(records[0].name).is_some());
        assert_eq!(lookup("not a registered launch"), None);
    }
}
