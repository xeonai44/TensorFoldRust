//! Media families' CUDA launch records (H3, Drama 3's backbone, tower,
//! codec; block-FP8 experts) in the registry.
//!
//! Port of `zig/src/core/contract/registry_media.zig` (72 lines). The two
//! tables are built by functions because Rust's `Default` is not const; the
//! record entries were copied by generator from the Zig source.

use super::limits::Usage;
use super::registry_shared_attention::{CudaRecord, NONE};
use crate::contract::limits::CudaLaunch;

/// The media families' recorded launches.
///
/// Upstream: `registry_media.zig:4  pub const cuda`.
pub fn cuda() -> [CudaRecord; 58] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "h3 h3_norm",
                symbol: "h3_norm",
                image: "h3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 25,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "h3 h3_gate_add",
                symbol: "h3_gate_add",
                image: "h3",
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
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "h3 h3_gate_mix",
                symbol: "h3_gate_mix",
                image: "h3",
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
                name: "h3 h3_swiglu",
                symbol: "h3_swiglu",
                image: "h3",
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
                name: "h3 h3_heads",
                symbol: "h3_heads",
                image: "h3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 234,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 234,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 234,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "h3 h3_pool",
                symbol: "h3_pool",
                image: "h3",
                threads: 32,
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
                name: "h3 h3_tile_scores",
                symbol: "h3_tile_scores",
                image: "h3",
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
                name: "h3 h3_coarse",
                symbol: "h3_coarse",
                image: "h3",
                threads: 32,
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
                    regs: 39,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "h3 h3_attention",
                symbol: "h3_attention",
                image: "h3",
                threads: 128,
                dynamic: 49152,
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
                    regs: 217,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 217,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "h3 h3_topk",
                symbol: "h3_topk",
                image: "h3",
                threads: 32,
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
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_gemv",
                symbol: "d3_gemv",
                image: "drama3",
                threads: 256,
                dynamic: 12288,
                ..CudaLaunch::default()
            },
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
                    regs: 62,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_rmsnorm",
                symbol: "d3_rmsnorm",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 19,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_add_rmsnorm",
                symbol: "d3_add_rmsnorm",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 19,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_embed_backbone",
                symbol: "d3_embed_backbone",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 20,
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
                name: "drama3 d3_conv_silu",
                symbol: "d3_conv_silu",
                image: "drama3",
                threads: 128,
                ..CudaLaunch::default()
            },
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
                name: "drama3 d3_gdn",
                symbol: "d3_gdn",
                image: "drama3",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 1024,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 1024,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 1024,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 1024,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 1024,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_gated_norm",
                symbol: "d3_gated_norm",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 28,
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
                name: "drama3 d3_qk_rope",
                symbol: "d3_qk_rope",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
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
                    regs: 30,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1168,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_attn_decode",
                symbol: "d3_attn_decode",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 38,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_attn_partial",
                symbol: "d3_attn_partial",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8256,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_attn_merge",
                symbol: "d3_attn_merge",
                image: "drama3",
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
                name: "drama3 d3_q_group",
                symbol: "d3_q_group",
                image: "drama3",
                threads: 256,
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
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_causal_softmax",
                symbol: "d3_causal_softmax",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 17,
                    static_: 272,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 272,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 272,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 272,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 272,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_attn_gate",
                symbol: "d3_attn_gate",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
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
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_bf16_f32",
                symbol: "d3_bf16_f32",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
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
                Usage {
                    regs: 10,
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
                name: "drama3 d3_router",
                symbol: "d3_router",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 17,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 592,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_swiglu",
                symbol: "d3_swiglu",
                image: "drama3",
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
                name: "drama3 d3_moe_combine",
                symbol: "d3_moe_combine",
                image: "drama3",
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
                name: "drama3 d3_act_quant",
                symbol: "d3_act_quant",
                image: "drama3",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 23,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 144,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_tower_mix",
                symbol: "d3_tower_mix",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 8336,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8336,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 8336,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 8336,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 8336,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_sample_main",
                symbol: "d3_sample_main",
                image: "drama3",
                threads: 1024,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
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
                    regs: 42,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 49,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_sample_main_fast",
                symbol: "d3_sample_main_fast",
                image: "drama3",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_sample_code",
                symbol: "d3_sample_code",
                image: "drama3",
                threads: 1024,
                dynamic: 32768,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 400,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_sample_code_fast",
                symbol: "d3_sample_code_fast",
                image: "drama3",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 25,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 3616,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_argmax_main",
                symbol: "d3_argmax_main",
                image: "drama3",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 12,
                    static_: 256,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 256,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 256,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 256,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 256,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_finish_frame",
                symbol: "d3_finish_frame",
                image: "drama3",
                threads: 32,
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
                name: "drama3 d3_next_input",
                symbol: "d3_next_input",
                image: "drama3",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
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
                name: "drama3 d3_copy_i32",
                symbol: "d3_copy_i32",
                image: "drama3",
                threads: 64,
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
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_codec c_vq_gather",
                symbol: "c_vq_gather",
                image: "drama3_codec",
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
                name: "drama3_codec c_vq_encode",
                symbol: "c_vq_encode",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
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
                    regs: 37,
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_codec c_rmsnorm",
                symbol: "c_rmsnorm",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 15,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_codec c_layernorm",
                symbol: "c_layernorm",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 21,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 132,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_codec c_rope_kv",
                symbol: "c_rope_kv",
                image: "drama3_codec",
                threads: 512,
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
                name: "drama3_codec c_attn",
                symbol: "c_attn",
                image: "drama3_codec",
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_codec c_add_gamma",
                symbol: "c_add_gamma",
                image: "drama3_codec",
                threads: 256,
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
                name: "drama3_codec c_silu_mul",
                symbol: "c_silu_mul",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 23,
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
                name: "drama3_codec c_gelu",
                symbol: "c_gelu",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 15,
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
                name: "drama3_codec c_bias",
                symbol: "c_bias",
                image: "drama3_codec",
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
                name: "drama3_codec c_snake",
                symbol: "c_snake",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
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
                    regs: 24,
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
                name: "drama3_codec c_dwconv7",
                symbol: "c_dwconv7",
                image: "drama3_codec",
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
                name: "drama3_codec c_copy",
                symbol: "c_copy",
                image: "drama3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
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
                Usage {
                    regs: 10,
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
                name: "drama3_fp8 decode gate-up",
                symbol: "_ZN9tf_d3_fp817fp8_expert_kernelILi2ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
                image: "drama3_fp8",
                threads: 128,
                ..CudaLaunch::default()
            },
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_fp8 decode down",
                symbol: "_ZN9tf_d3_fp817fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
                image: "drama3_fp8",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 116,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 116,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 116,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_fp8 prompt gate-up",
                symbol: "_ZN9tf_d3_fp824fp8_expert_prompt_kernelILi2ELi4ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
                image: "drama3_fp8",
                threads: 128,
                ..CudaLaunch::default()
            },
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
                    regs: 216,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 216,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3_fp8 prompt down",
                symbol: "_ZN9tf_d3_fp824fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
                image: "drama3_fp8",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 203,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 203,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 203,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 213,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 213,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fp8_experts prompt gate-up",
                symbol: "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                image: "fp8_experts",
                threads: 128,
                ..CudaLaunch::default()
            },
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
                    regs: 218,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 218,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fp8_experts prompt down f32",
                symbol: "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                image: "fp8_experts",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 197,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 221,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 221,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fp8_experts prompt down bf16",
                symbol: "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
                image: "fp8_experts",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 197,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 221,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 221,
                    static_: 32768,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// Launches still owed nvcc receipts; qualification refuses each SM until its
/// receipt lands.
///
/// Upstream: `registry_media.zig:67  pub const cuda_pending`.
pub fn cuda_pending() -> [CudaRecord; 2] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_router_compact",
                symbol: "d3_router_compact",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: NONE,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "drama3 d3_cfg_mix",
                symbol: "d3_cfg_mix",
                image: "drama3",
                threads: 256,
                ..CudaLaunch::default()
            },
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
                    regs: 0,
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
            later_pending: true,
            ..CudaRecord::default()
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's registry walks live in the unported registry tests; this
    /// one pins both tables' size and a few retained values.
    #[test]
    fn the_media_tables_are_whole() {
        let cuda = cuda();
        assert_eq!(cuda.len(), 58);
        assert_eq!(cuda[0].launch.symbol, "h3_norm");
        assert_eq!(cuda[0].usage[0].regs, 25);
        assert_eq!(cuda[0].usage[0].static_, 128);
        assert!(cuda.iter().all(|r| r.launch.threads > 0));
        assert!(
            cuda.iter()
                .any(|r| r.launch.dynamic == 65536 && r.launch.opt_in)
        );
        let pending = cuda_pending();
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0].launch.name, "drama3 d3_router_compact");
        assert_eq!(pending[0].usage, NONE);
        assert!(pending[1].later_pending);
    }
}
