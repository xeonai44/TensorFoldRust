//! ZONOS3 Mini's CUDA launches: the backbone (`zonos3.cu`), the codec
//! decoder, the codec encoder and its SSL teacher.
//!
//! Port of `zig/src/core/contract/zonos3_cuda_records.zig` (67 lines). The
//! tables are functions because Rust's `Default` is not const.

use super::limits::Usage;
use super::registry_shared_attention::{CudaRecord, Override};
use crate::contract::limits::CudaLaunch;

/// nvcc 13.0's usage, the compiler of the release fatbins.
///
/// Upstream: `zonos3_cuda_records.zig:5  pub const cuda`.
pub fn cuda() -> [CudaRecord; 40] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_embed",
                symbol: "z3_embed",
                image: "zonos3",
                threads: 256,
                ..CudaLaunch::default()
            },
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
                    regs: 40,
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
                name: "zonos3 z3_rmsnorm",
                symbol: "z3_rmsnorm",
                image: "zonos3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 14,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 15,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 15,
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
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_attnres",
                symbol: "z3_attnres",
                image: "zonos3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 384,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 384,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 384,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 384,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 384,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_linear",
                symbol: "z3_linear",
                image: "zonos3",
                threads: 256,
                dynamic: 16384,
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
                name: "zonos3 z3_conv_silu",
                symbol: "z3_conv_silu",
                image: "zonos3",
                threads: 256,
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
                name: "zonos3 z3_gdn_prep",
                symbol: "z3_gdn_prep",
                image: "zonos3",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 20,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_gdn",
                symbol: "z3_gdn",
                image: "zonos3",
                threads: 128,
                ..CudaLaunch::default()
            },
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_gated_norm",
                symbol: "z3_gated_norm",
                image: "zonos3",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 22,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_attn_prep",
                symbol: "z3_attn_prep",
                image: "zonos3",
                threads: 512,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 512,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_attention",
                symbol: "z3_attention",
                image: "zonos3",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 126,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3 z3_mul_silu",
                symbol: "z3_mul_silu",
                image: "zonos3",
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
                name: "zonos3 z3_route",
                symbol: "z3_route",
                image: "zonos3",
                threads: 32,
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
                name: "zonos3 z3_combine",
                symbol: "z3_combine",
                image: "zonos3",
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
                name: "zonos3 z3_softcap",
                symbol: "z3_softcap",
                image: "zonos3",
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
                name: "zonos3_codec zc_linear",
                symbol: "zc_linear",
                image: "zonos3_codec",
                threads: 256,
                dynamic: 23552,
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
                name: "zonos3_codec zc_layernorm",
                symbol: "zc_layernorm",
                image: "zonos3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 17,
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
                    regs: 23,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_attn_prep",
                symbol: "zc_attn_prep",
                image: "zonos3_codec",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 21,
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_attention",
                symbol: "zc_attention",
                image: "zonos3_codec",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 163,
                    static_: 33408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 33408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 33408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 33408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 33408,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_add_scaled",
                symbol: "zc_add_scaled",
                image: "zonos3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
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
                Usage {
                    regs: 12,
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
                name: "zonos3_codec zc_gelu",
                symbol: "zc_gelu",
                image: "zonos3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_patch_up",
                symbol: "zc_patch_up",
                image: "zonos3_codec",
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
                name: "zonos3_codec zc_dwconv",
                symbol: "zc_dwconv",
                image: "zonos3_codec",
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
                name: "zonos3_codec zc_gather",
                symbol: "zc_gather",
                image: "zonos3_codec",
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
                name: "zonos3_codec zc_latent",
                symbol: "zc_latent",
                image: "zonos3_codec",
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
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_spec",
                symbol: "zc_spec",
                image: "zonos3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_ola",
                symbol: "zc_ola",
                image: "zonos3_codec",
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
                    regs: 72,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_codec zc_mix",
                symbol: "zc_mix",
                image: "zonos3_codec",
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
                    regs: 23,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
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
                name: "zonos3_codec zc_resample",
                symbol: "zc_resample",
                image: "zonos3_codec",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 19,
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
                name: "zonos3_encoder ze_resample_in",
                symbol: "ze_resample_in",
                image: "zonos3_encoder",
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
                name: "zonos3_encoder ze_conv",
                symbol: "ze_conv",
                image: "zonos3_encoder",
                threads: 256,
                dynamic: 4096,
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
                name: "zonos3_encoder ze_snake",
                symbol: "ze_snake",
                image: "zonos3_encoder",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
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
                Usage {
                    regs: 19,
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
                name: "zonos3_encoder ze_add",
                symbol: "ze_add",
                image: "zonos3_encoder",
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
                name: "zonos3_encoder ze_patch_down",
                symbol: "ze_patch_down",
                image: "zonos3_encoder",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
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
                name: "zonos3_encoder ze_sub",
                symbol: "ze_sub",
                image: "zonos3_encoder",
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
                name: "zonos3_encoder ze_nearest",
                symbol: "ze_nearest",
                image: "zonos3_encoder",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 27,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "zonos3_encoder ze_sub_code",
                symbol: "ze_sub_code",
                image: "zonos3_encoder",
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
                name: "zonos3_teacher zt_swish",
                symbol: "zt_swish",
                image: "zonos3_teacher",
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
                name: "zonos3_teacher zt_glu",
                symbol: "zt_glu",
                image: "zonos3_teacher",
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
                name: "zonos3_teacher zt_dwconv",
                symbol: "zt_dwconv",
                image: "zonos3_teacher",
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
                name: "zonos3_teacher zt_attention",
                symbol: "zt_attention",
                image: "zonos3_teacher",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 166,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 252,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 252,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 254,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// nvcc 13.2 where it differs.
///
/// Upstream: `zonos3_cuda_records.zig:49  pub const cuda_132`.
pub fn cuda_132() -> [Override; 7] {
    [
        Override {
            name: "zonos3 z3_attention",
            usage: [
                Usage {
                    regs: 126,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33920,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "zonos3 z3_conv_silu",
            usage: [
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
                Usage {
                    regs: 39,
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
            ],
        },
        Override {
            name: "zonos3 z3_embed",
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
        },
        Override {
            name: "zonos3_codec zc_dwconv",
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
        },
        Override {
            name: "zonos3_codec zc_resample",
            usage: [
                Usage {
                    regs: 19,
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
        },
        Override {
            name: "zonos3_encoder ze_resample_in",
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
        },
        Override {
            name: "zonos3_teacher zt_attention",
            usage: [
                Usage {
                    regs: 166,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 252,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 252,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 253,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 253,
                    static_: 33700,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins both tables and
    /// that every override names a recorded base and differs from it.
    #[test]
    fn the_zonos3_records_are_whole() {
        let cuda = cuda();
        assert_eq!(cuda.len(), 40);
        assert!(cuda.iter().all(|r| r.launch.threads > 0));
        let over = cuda_132();
        assert_eq!(over.len(), 7);
        for o in &over {
            let base = cuda
                .iter()
                .find(|r| r.launch.name == o.name)
                .expect("a base");
            assert_ne!(o.usage, base.usage);
        }
    }
}
