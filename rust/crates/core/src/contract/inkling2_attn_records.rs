//! Inkling 2's inkling2_attn, inkling2_pattn images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
//!
//! Port of `zig/src/core/contract/inkling2_attn_records.zig` (18 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_attn tf_ink2_prep",
            symbol: "tf_ink2_prep",
            image: "inkling2_attn",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_attn tf_ink2_rel_table",
            symbol: "tf_ink2_rel_table",
            image: "inkling2_attn",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 31,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_attn tf_ink2_attn",
            symbol: "tf_ink2_attn",
            image: "inkling2_attn",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 208,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 208,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 208,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 188,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 188,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_attn tf_ink2_attn_fold",
            symbol: "tf_ink2_attn_fold",
            image: "inkling2_attn",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 254,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 254,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_attn tf_ink2_merge",
            symbol: "tf_ink2_merge",
            image: "inkling2_attn",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_pattn tf_ink2_attn_prompt",
            symbol: "tf_ink2_attn_prompt",
            image: "inkling2_pattn",
            threads: 256,
            dynamic: 98304,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
