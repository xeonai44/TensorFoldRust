//! Native dense mixers keep source-derived Metal ceilings and nvcc 13.0 CUDA
//! receipts only on sm_121.
//!
//! Port of `zig/src/core/contract/qwen4_records.zig` (57 lines). Both
//! comptime blocks are expanded by hand: the CUDA receipts now const-call
//! `measurements::qwen4_130_sm121::usage`, and the Metal table is the
//! production launches with their five control variants (one skipped for
//! `qwen4_idx_select`) plus the exlr8 jobs launch.

use crate::contract::limits::{CudaLaunch, MetalLaunch};
use crate::contract::measurements::qwen4_130_sm121;
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_dense_act",
            symbol: "qwen4_dense_act",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_dense_act_bad_nan",
            symbol: "qwen4_dense_act_bad_nan",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act_bad_nan"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_dense_act_bad_repeat",
            symbol: "qwen4_dense_act_bad_repeat",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act_bad_repeat"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_dense_act_bad_tail",
            symbol: "qwen4_dense_act_bad_tail",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_dense_act_bad_tail"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_gate",
            symbol: "qwen4_ple_gate",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_gate_bad_nan",
            symbol: "qwen4_ple_gate_bad_nan",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_nan"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_gate_bad_repeat",
            symbol: "qwen4_ple_gate_bad_repeat",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_repeat"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_gate_bad_tail",
            symbol: "qwen4_ple_gate_bad_tail",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_tail"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_gate_bad_sums",
            symbol: "qwen4_ple_gate_bad_sums",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_gate_bad_sums"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_conv",
            symbol: "qwen4_ple_conv",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_conv_bad_nan",
            symbol: "qwen4_ple_conv_bad_nan",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_nan"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_conv_bad_repeat",
            symbol: "qwen4_ple_conv_bad_repeat",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_repeat"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_conv_bad_tail",
            symbol: "qwen4_ple_conv_bad_tail",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_tail"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_ple qwen4_ple_conv_bad_sums",
            symbol: "qwen4_ple_conv_bad_sums",
            image: "qwen4_ple",
            threads: 512,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_ple qwen4_ple_conv_bad_sums"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_gdn qwen4_gdn_chain_bad_nan",
            symbol: "qwen4_gdn_chain_bad_nan",
            image: "qwen4_gdn",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_nan"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_gdn qwen4_gdn_chain_bad_repeat",
            symbol: "qwen4_gdn_chain_bad_repeat",
            image: "qwen4_gdn",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_repeat"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_gdn qwen4_gdn_chain_bad_tail",
            symbol: "qwen4_gdn_chain_bad_tail",
            image: "qwen4_gdn",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_tail"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_gdn qwen4_gdn_chain_bad_sums",
            symbol: "qwen4_gdn_chain_bad_sums",
            image: "qwen4_gdn",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain_bad_sums"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

pub const METAL: &[MetalLaunch] = &[
    MetalLaunch {
        name: "qwen4-native moe q4_route",
        threads: 1,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_nan q4_route",
        threads: 1,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_repeat q4_route",
        threads: 1,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_tail q4_route",
        threads: 1,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_sums q4_route",
        threads: 1,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe q4_mix",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_nan q4_mix",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_repeat q4_mix",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_tail q4_mix",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native moe bad_sums q4_mix",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc qwen4_hc_sums",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_nan qwen4_hc_sums",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_repeat qwen4_hc_sums",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_tail qwen4_hc_sums",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_sums qwen4_hc_sums",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc qwen4_hc_normed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_nan qwen4_hc_normed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_repeat qwen4_hc_normed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_tail qwen4_hc_normed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_sums qwen4_hc_normed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc qwen4_hc_mix",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_nan qwen4_hc_mix",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_repeat qwen4_hc_mix",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_tail qwen4_hc_mix",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_sums qwen4_hc_mix",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc qwen4_dense_act",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_nan qwen4_dense_act",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_repeat qwen4_dense_act",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_tail qwen4_dense_act",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native hc bad_sums qwen4_dense_act",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-silu qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-silu bad_nan qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-silu bad_repeat qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-silu bad_tail qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-silu bad_sums qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-sigmoid qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-sigmoid bad_nan qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-sigmoid bad_repeat qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-sigmoid bad_tail qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native gdn-sigmoid bad_sums qwen4_gdn_chain",
        threads: 1024,
        tg_memory: 16704,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa qwen4_attn_prep",
        threads: 256,
        tg_memory: 1056,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_nan qwen4_attn_prep",
        threads: 256,
        tg_memory: 1056,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_repeat qwen4_attn_prep",
        threads: 256,
        tg_memory: 1056,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_tail qwen4_attn_prep",
        threads: 256,
        tg_memory: 1056,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_sums qwen4_attn_prep",
        threads: 256,
        tg_memory: 1056,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa qwen4_idx_pool",
        threads: 128,
        tg_memory: 528,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_nan qwen4_idx_pool",
        threads: 128,
        tg_memory: 528,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_repeat qwen4_idx_pool",
        threads: 128,
        tg_memory: 528,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_tail qwen4_idx_pool",
        threads: 128,
        tg_memory: 528,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_sums qwen4_idx_pool",
        threads: 128,
        tg_memory: 528,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa qwen4_idx_scores",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_nan qwen4_idx_scores",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_repeat qwen4_idx_scores",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_tail qwen4_idx_scores",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_sums qwen4_idx_scores",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa qwen4_idx_select",
        threads: 1024,
        tg_memory: 17680,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_nan qwen4_idx_select",
        threads: 1024,
        tg_memory: 17680,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_repeat qwen4_idx_select",
        threads: 1024,
        tg_memory: 17680,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_tail qwen4_idx_select",
        threads: 1024,
        tg_memory: 17680,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa qwen4_attn_parts",
        threads: 256,
        tg_memory: 8256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_nan qwen4_attn_parts",
        threads: 256,
        tg_memory: 8256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_repeat qwen4_attn_parts",
        threads: 256,
        tg_memory: 8256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_tail qwen4_attn_parts",
        threads: 256,
        tg_memory: 8256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_sums qwen4_attn_parts",
        threads: 256,
        tg_memory: 8256,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa qwen4_attn_merge",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_nan qwen4_attn_merge",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_repeat qwen4_attn_merge",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_tail qwen4_attn_merge",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native qsa bad_sums qwen4_attn_merge",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple qwen4_ple_gate",
        threads: 256,
        tg_memory: 96,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_nan qwen4_ple_gate",
        threads: 256,
        tg_memory: 96,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_repeat qwen4_ple_gate",
        threads: 256,
        tg_memory: 96,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_tail qwen4_ple_gate",
        threads: 256,
        tg_memory: 96,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_sums qwen4_ple_gate",
        threads: 256,
        tg_memory: 96,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple qwen4_ple_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_nan qwen4_ple_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_repeat qwen4_ple_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_tail qwen4_ple_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native ple bad_sums qwen4_ple_conv",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen4-native exlr8 q4_exlr8_jobs",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn qwen4_launches_keep_their_sm_121_receipts_and_fit_every_apple_family() {
    use crate::contract::limits::Usage;
    use crate::contract::registry;
    for r in CUDA {
        assert!(r.later_pending);
        // the receipt is sm_121's alone: the other four SMs stay unmeasured
        assert!(r.usage[..4].iter().all(|u| *u == Usage::DEFAULT));
        assert!(r.usage[4].regs > 0);
    }
    assert_eq!(registry::check_metal(METAL, true), 0);
}
