//! Optimized Qwen decode resources from nvcc 13.0 and independent later
//! compiler sets.
//!
//! Port of `zig/src/core/contract/qwen_decode_pending.zig` (21 lines).
//! Upstream's tuple-driven loop over names, thread counts and usage arrays is
//! expanded by hand (its eighth usage array is unused upstream and is not
//! carried over).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_topk_slices",
            symbol: "tf_topk_slices",
            image: "sample",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 16448,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 16448,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 16448,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 16448,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 16448,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_topk_merge",
            symbol: "tf_topk_merge",
            image: "sample",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_topk_merge_rows",
            symbol: "tf_topk_merge_rows",
            image: "sample",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_norm",
            symbol: "tf_q35_norm",
            image: "qwen35",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 54,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 16416,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_sums",
            symbol: "tf_q35_sums",
            image: "qwen35",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_argmax_slices",
            symbol: "tf_q35_argmax_slices",
            image: "qwen35",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 64,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_argmax_merge",
            symbol: "tf_q35_argmax_merge",
            image: "qwen35",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
