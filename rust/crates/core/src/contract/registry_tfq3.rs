//! TFQ3 launch geometry and nvcc 13.0's usage on sm_80/86/89/120/121, measured on a GB10; later compilers stay pending.
//!
//! Port of `zig/src/core/contract/tfq3_records.zig` (79 lines). The
//! comptime `measured`/`fixed` expansion is materialized; the table is a
//! function because Rust's `Default` is not const.

use super::limits::Usage;
use super::registry_shared_attention::CudaRecord;
use crate::contract::limits::CudaLaunch;

/// The recorded launches, later compilers pending.
///
/// Upstream: `tfq3_records.zig:40  pub const cuda`.
pub fn cuda() -> [CudaRecord; 28] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_fwht_x",
                symbol: "tf_tfq3_fwht_x",
                image: "tfq3",
                threads: 32,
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
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_fwht_y",
                symbol: "tf_tfq3_fwht_y",
                image: "tfq3",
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
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_gu_swiglu",
                symbol: "tf_tfq3_moe_gu_swiglu",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_gu_softcap",
                symbol: "tf_tfq3_moe_gu_softcap",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 1024,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_down",
                symbol: "tf_tfq3_moe_down",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 512,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_gu_swiglu_mma16",
                symbol: "tf_tfq3_moe_gu_swiglu_mma16",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 64,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_gu_swiglu_mma32",
                symbol: "tf_tfq3_moe_gu_swiglu_mma32",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 96,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 102,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 102,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_gu_swiglu_mma64",
                symbol: "tf_tfq3_moe_gu_swiglu_mma64",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 40448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 40448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 40448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 40448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 40448,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_down_mma16",
                symbol: "tf_tfq3_moe_down_mma16",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 56,
                    static_: 10560,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10560,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10560,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10560,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10560,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_down_mma32",
                symbol: "tf_tfq3_moe_down_mma32",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 70,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 70,
                    static_: 16512,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_moe_down_mma64",
                symbol: "tf_tfq3_moe_down_mma64",
                image: "tfq3_moe",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 102,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 102,
                    static_: 33024,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_glu_contract",
                symbol: "tf_tfq3_glu_contract",
                image: "tfq3_moe",
                threads: 32,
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
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_fwht_x",
                symbol: "tf_tfq4_fwht_x",
                image: "tfq4",
                threads: 32,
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
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_e8p_dense_trained",
                symbol: "tf_tfq4_e8p_dense_trained",
                image: "tfq4",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 94,
                    static_: 13312,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 95,
                    static_: 13312,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 95,
                    static_: 13312,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 89,
                    static_: 13312,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 89,
                    static_: 13312,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_e8p_dense_e8p",
                symbol: "tf_tfq4_e8p_dense_e8p",
                image: "tfq4",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 127,
                    static_: 13824,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 13824,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 13824,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 92,
                    static_: 13824,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 92,
                    static_: 13824,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_e8p_dense_e8p1024",
                symbol: "tf_tfq4_e8p_dense_e8p1024",
                image: "tfq4",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 127,
                    static_: 26880,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 26880,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 26880,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 92,
                    static_: 26880,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 92,
                    static_: 26880,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_moe_gu_swiglu",
                symbol: "tf_tfq4_moe_gu_swiglu",
                image: "tfq4",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 66,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 66,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_moe_gu_softcap",
                symbol: "tf_tfq4_moe_gu_softcap",
                image: "tfq4",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 65,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 65,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 18752,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq4_moe_down",
                symbol: "tf_tfq4_moe_down",
                image: "tfq4",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 56,
                    static_: 18240,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 52,
                    static_: 18240,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 52,
                    static_: 18240,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 50,
                    static_: 18240,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 50,
                    static_: 18240,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_sk8_3b",
                symbol: "tf_tfq3_wmma_sk8_3b",
                image: "tfq3",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 60,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_fused_3b",
                symbol: "tf_tfq3_wmma_fused_3b",
                image: "tfq3",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 47,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_prefill64_3b",
                symbol: "tf_tfq3_wmma_prefill64_3b",
                image: "tfq3",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 130,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 130,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_sk8_4b",
                symbol: "tf_tfq3_wmma_sk8_4b",
                image: "tfq3",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 55,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_fused_4b",
                symbol: "tf_tfq3_wmma_fused_4b",
                image: "tfq3",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 47,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_prefill64_4b",
                symbol: "tf_tfq3_wmma_prefill64_4b",
                image: "tfq3",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_sk8_5b",
                symbol: "tf_tfq3_wmma_sk8_5b",
                image: "tfq3",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 62,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 7424,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_fused_5b",
                symbol: "tf_tfq3_wmma_fused_5b",
                image: "tfq3",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 10496,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            later_pending: true,
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tfq3 tf_tfq3_wmma_prefill64_5b",
                symbol: "tf_tfq3_wmma_prefill64_5b",
                image: "tfq3",
                threads: 256,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32768,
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

    /// Upstream has no walk for this file; this one pins the 28 records,
    /// their uniqueness and the pending flag.
    #[test]
    fn the_tfq3_records_are_whole() {
        let cuda = cuda();
        assert_eq!(cuda.len(), 28);
        assert!(
            cuda.iter()
                .all(|r| r.later_pending && r.launch.min_sm == 80)
        );
        let mut names: Vec<&str> = cuda.iter().map(|r| r.launch.symbol).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), cuda.len());
        assert!(
            cuda.iter()
                .any(|r| r.launch.symbol == "tf_tfq3_wmma_sk8_3b" && r.launch.threads == 128)
        );
        assert!(
            cuda.iter()
                .any(|r| r.launch.symbol == "tf_tfq3_wmma_fused_5b" && r.launch.threads == 256)
        );
    }
}
