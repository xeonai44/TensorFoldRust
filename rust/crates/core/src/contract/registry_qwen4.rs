//! Qwen4's scalar HC activations and weight-only projections: their thread
//! reservations, and the nvcc 13.0 receipts recorded on sm_121 only.
//!
//! Port of `hc_activation_records.zig` and `weight_only_records.zig`. Both
//! tables are built by comptime loops upstream; the generator materialized
//! them. The tables are functions because Rust's `Default` is not const.

use super::limits::{CudaLaunch, MetalLaunch};
use super::registry_shared_attention::CudaRecord;
use crate::contract::measurements::qwen4_130_sm121;

/// Scalar HC activations and pointwise kernels, 256 threads each.
///
/// Upstream: `hc_activation_records.zig`.
pub mod hc_activation_records {
    use super::*;

    /// Upstream: `hc_activation_records.zig:6  pub const cuda`.
    pub fn cuda() -> [CudaRecord; 8] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_activation",
                    symbol: "qwen4_hc_activation",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_activation_bad_nan",
                    symbol: "qwen4_hc_activation_bad_nan",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_activation_bad_repeat",
                    symbol: "qwen4_hc_activation_bad_repeat",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_activation_bad_tail",
                    symbol: "qwen4_hc_activation_bad_tail",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_pointwise",
                    symbol: "qwen4_hc_pointwise",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_pointwise_bad_nan",
                    symbol: "qwen4_hc_pointwise_bad_nan",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_pointwise_bad_repeat",
                    symbol: "qwen4_hc_pointwise_bad_repeat",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_hc_pointwise_bad_tail",
                    symbol: "qwen4_hc_pointwise_bad_tail",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `hc_activation_records.zig:11  pub const metal`.
    pub fn metal() -> [MetalLaunch; 8] {
        [
            MetalLaunch {
                name: "hc-activation qwen4_hc_activation",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-activation qwen4_hc_activation_bad_nan",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-activation qwen4_hc_activation_bad_repeat",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-activation qwen4_hc_activation_bad_tail",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-pointwise qwen4_hc_pointwise",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-pointwise qwen4_hc_pointwise_bad_nan",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-pointwise qwen4_hc_pointwise_bad_repeat",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hc-pointwise qwen4_hc_pointwise_bad_tail",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Weight-only projections, 128 threads on CUDA and Metal, and the GDN chain.
///
/// Upstream: `weight_only_records.zig`.
pub mod weight_only_records {
    use super::*;

    /// Upstream: `weight_only_records.zig:7  pub const cuda`.
    pub fn cuda() -> [CudaRecord; 6] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_projection tf_qwen4_projection",
                    symbol: "tf_qwen4_projection",
                    image: "qwen4_projection",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_projection tf_qwen4_projection"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_projection tf_qwen4_projection_bad_nan",
                    symbol: "tf_qwen4_projection_bad_nan",
                    image: "qwen4_projection",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_projection tf_qwen4_projection_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_projection tf_qwen4_projection_bad_repeat",
                    symbol: "tf_qwen4_projection_bad_repeat",
                    image: "qwen4_projection",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_projection tf_qwen4_projection_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_projection tf_qwen4_projection_bad_tail",
                    symbol: "tf_qwen4_projection_bad_tail",
                    image: "qwen4_projection",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_projection tf_qwen4_projection_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_projection tf_qwen4_projection_bad_sums",
                    symbol: "tf_qwen4_projection_bad_sums",
                    image: "qwen4_projection",
                    threads: 128,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_projection tf_qwen4_projection_bad_sums"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_gdn qwen4_gdn_chain",
                    symbol: "qwen4_gdn_chain",
                    image: "qwen4_gdn",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain"),
                later_pending: true,
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `weight_only_records.zig:17  pub const metal`.
    pub fn metal() -> [MetalLaunch; 5] {
        [
            MetalLaunch {
                name: "weight-only tf_weight_only_projection",
                threads: 128,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "weight-only tf_weight_only_projection_bad_nan",
                threads: 128,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "weight-only tf_weight_only_projection_bad_repeat",
                threads: 128,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "weight-only tf_weight_only_projection_bad_tail",
                threads: 128,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "weight-only tf_weight_only_projection_bad_sums",
                threads: 128,
                reserved: 128,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Qwen4's native dense mixers: CUDA receipts on sm_121 and the Metal
/// pipeline ceilings.
///
/// Upstream: `qwen4_records.zig`.
pub mod qwen4_records {
    use super::*;

    /// Upstream: `qwen4_records.zig:7  pub const cuda`.
    pub fn cuda() -> [CudaRecord; 18] {
        [
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_dense_act",
                    symbol: "qwen4_dense_act",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_dense_act_bad_nan",
                    symbol: "qwen4_dense_act_bad_nan",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_dense_act_bad_repeat",
                    symbol: "qwen4_dense_act_bad_repeat",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_hc qwen4_dense_act_bad_tail",
                    symbol: "qwen4_dense_act_bad_tail",
                    image: "qwen4_hc",
                    threads: 256,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_gate",
                    symbol: "qwen4_ple_gate",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_gate_bad_nan",
                    symbol: "qwen4_ple_gate_bad_nan",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_gate_bad_repeat",
                    symbol: "qwen4_ple_gate_bad_repeat",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_gate_bad_tail",
                    symbol: "qwen4_ple_gate_bad_tail",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_gate_bad_sums",
                    symbol: "qwen4_ple_gate_bad_sums",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_sums"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_conv",
                    symbol: "qwen4_ple_conv",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_conv_bad_nan",
                    symbol: "qwen4_ple_conv_bad_nan",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_conv_bad_repeat",
                    symbol: "qwen4_ple_conv_bad_repeat",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_conv_bad_tail",
                    symbol: "qwen4_ple_conv_bad_tail",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_ple qwen4_ple_conv_bad_sums",
                    symbol: "qwen4_ple_conv_bad_sums",
                    image: "qwen4_ple",
                    threads: 512,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_sums"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_gdn qwen4_gdn_chain_bad_nan",
                    symbol: "qwen4_gdn_chain_bad_nan",
                    image: "qwen4_gdn",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_nan"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_gdn qwen4_gdn_chain_bad_repeat",
                    symbol: "qwen4_gdn_chain_bad_repeat",
                    image: "qwen4_gdn",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_repeat"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_gdn qwen4_gdn_chain_bad_tail",
                    symbol: "qwen4_gdn_chain_bad_tail",
                    image: "qwen4_gdn",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_tail"),
                later_pending: true,
                ..CudaRecord::default()
            },
            CudaRecord {
                launch: CudaLaunch {
                    name: "qwen4_gdn qwen4_gdn_chain_bad_sums",
                    symbol: "qwen4_gdn_chain_bad_sums",
                    image: "qwen4_gdn",
                    threads: 1024,
                    ..CudaLaunch::default()
                },
                usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_sums"),
                later_pending: true,
                ..CudaRecord::default()
            },
        ]
    }

    /// Upstream: `qwen4_records.zig:24  pub const metal`.
    pub fn metal() -> [MetalLaunch; 80] {
        [
            MetalLaunch {
                name: "qwen4-native moe q4_route",
                threads: 1,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_nan q4_route",
                threads: 1,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_repeat q4_route",
                threads: 1,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_tail q4_route",
                threads: 1,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_sums q4_route",
                threads: 1,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe q4_mix",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_nan q4_mix",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_repeat q4_mix",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_tail q4_mix",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native moe bad_sums q4_mix",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc qwen4_hc_sums",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_nan qwen4_hc_sums",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_repeat qwen4_hc_sums",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_tail qwen4_hc_sums",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_sums qwen4_hc_sums",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc qwen4_hc_normed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_nan qwen4_hc_normed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_repeat qwen4_hc_normed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_tail qwen4_hc_normed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_sums qwen4_hc_normed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc qwen4_hc_mix",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_nan qwen4_hc_mix",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_repeat qwen4_hc_mix",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_tail qwen4_hc_mix",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_sums qwen4_hc_mix",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc qwen4_dense_act",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_nan qwen4_dense_act",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_repeat qwen4_dense_act",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_tail qwen4_dense_act",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native hc bad_sums qwen4_dense_act",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-silu qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-silu bad_nan qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-silu bad_repeat qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-silu bad_tail qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-silu bad_sums qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-sigmoid qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-sigmoid bad_nan qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-sigmoid bad_repeat qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-sigmoid bad_tail qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native gdn-sigmoid bad_sums qwen4_gdn_chain",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa qwen4_attn_prep",
                threads: 256,
                tg_memory: 1056,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_nan qwen4_attn_prep",
                threads: 256,
                tg_memory: 1056,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_repeat qwen4_attn_prep",
                threads: 256,
                tg_memory: 1056,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_tail qwen4_attn_prep",
                threads: 256,
                tg_memory: 1056,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_sums qwen4_attn_prep",
                threads: 256,
                tg_memory: 1056,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa qwen4_idx_pool",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_nan qwen4_idx_pool",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_repeat qwen4_idx_pool",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_tail qwen4_idx_pool",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_sums qwen4_idx_pool",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa qwen4_idx_scores",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_nan qwen4_idx_scores",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_repeat qwen4_idx_scores",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_tail qwen4_idx_scores",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_sums qwen4_idx_scores",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa qwen4_idx_select",
                threads: 1024,
                tg_memory: 17680,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_nan qwen4_idx_select",
                threads: 1024,
                tg_memory: 17680,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_repeat qwen4_idx_select",
                threads: 1024,
                tg_memory: 17680,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_tail qwen4_idx_select",
                threads: 1024,
                tg_memory: 17680,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa qwen4_attn_parts",
                threads: 256,
                tg_memory: 8256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_nan qwen4_attn_parts",
                threads: 256,
                tg_memory: 8256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_repeat qwen4_attn_parts",
                threads: 256,
                tg_memory: 8256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_tail qwen4_attn_parts",
                threads: 256,
                tg_memory: 8256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_sums qwen4_attn_parts",
                threads: 256,
                tg_memory: 8256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa qwen4_attn_merge",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_nan qwen4_attn_merge",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_repeat qwen4_attn_merge",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_tail qwen4_attn_merge",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native qsa bad_sums qwen4_attn_merge",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple qwen4_ple_gate",
                threads: 256,
                tg_memory: 96,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_nan qwen4_ple_gate",
                threads: 256,
                tg_memory: 96,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_repeat qwen4_ple_gate",
                threads: 256,
                tg_memory: 96,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_tail qwen4_ple_gate",
                threads: 256,
                tg_memory: 96,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_sums qwen4_ple_gate",
                threads: 256,
                tg_memory: 96,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple qwen4_ple_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_nan qwen4_ple_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_repeat qwen4_ple_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_tail qwen4_ple_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native ple bad_sums qwen4_ple_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen4-native exlr8 q4_exlr8_jobs",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::limits::SMS;
    use crate::contract::registry_shared_attention::NONE;

    /// Upstream has no walk for the HC tables; this one pins the counts, the
    /// sm_121-only receipts and the Metal reservations.
    #[test]
    fn the_hc_tables_are_whole() {
        let cuda = hc_activation_records::cuda();
        assert_eq!(cuda.len(), 8);
        assert_eq!(hc_activation_records::metal().len(), 8);
        for r in &cuda {
            assert!(r.later_pending);
            for (sm, u) in SMS.iter().zip(r.usage) {
                assert_eq!(
                    u.regs != 0,
                    sm.sm == 121,
                    "{} on sm_{}",
                    r.launch.name,
                    sm.sm
                );
            }
        }
        for m in hc_activation_records::metal() {
            assert_eq!(m.threads, 256);
            assert_eq!(m.reserved, 256);
            assert_eq!(m.tg_memory, 0);
        }
    }

    /// Upstream: `weight_only_records.zig:22  test "weight-only limits:
    /// unmeasured CUDA compiles never count as a pass"`. Its Metal half runs
    /// `checkMetal` (unported), so that half is pinned by fields instead.
    #[test]
    fn the_unmeasured_compiles_never_count_as_a_pass() {
        for record in weight_only_records::cuda() {
        assert_eq!(
            crate::contract::registry::check_metal(&weight_only_records::metal(), true),
            0
        );
            assert_eq!(
                super::super::registry::check_cuda(&[record], true),
                SMS.len() - 1
            );
            let mut missing = record;
            missing.usage = NONE;
            assert_eq!(
                super::super::registry::check_cuda(&[missing], true),
                SMS.len()
            );
        }
        let metal = weight_only_records::metal();
        assert_eq!(metal.len(), 5);
        for m in metal {
            assert_eq!(m.threads, 128);
            assert_eq!(m.reserved, 128);
            assert_eq!(m.tg_memory, 0);
        }
    }

    /// Upstream has no walk for the Qwen4 table; this one pins the inventory
    /// rules (the two skips) and the Metal controls.
    #[test]
    fn the_qwen4_tables_follow_the_inventory() {
        let cuda = qwen4_records::cuda();
        assert_eq!(cuda.len(), 18);
        assert!(cuda.iter().all(|r| r.later_pending));
        assert!(cuda
            .iter()
            .any(|r| r.launch.name == "qwen4_hc qwen4_dense_act_bad_tail"));
        assert!(!cuda
            .iter()
            .any(|r| r.launch.name == "qwen4_hc qwen4_dense_act_bad_sums"));
        assert!(!cuda
            .iter()
            .any(|r| r.launch.name == "qwen4_gdn qwen4_gdn_chain"));
        let metal = qwen4_records::metal();
        assert_eq!(metal.len(), 80);
        assert!(metal
            .iter()
            .any(|m| m.name == "qwen4-native qsa bad_nan qwen4_idx_select"));
        assert!(!metal
            .iter()
            .any(|m| m.name == "qwen4-native qsa bad_sums qwen4_idx_select"));
        assert_eq!(
            metal.last().unwrap().name,
            "qwen4-native exlr8 q4_exlr8_jobs"
        );
        assert_eq!(metal[0].tg_memory, 0);
    }
}
