//! mHC launches; nvcc 13.0 resources live in measurements/main_130.zig.
//! Releases 13.1 through 13.3 remain pending.
//!
//! Port of `zig/src/core/contract/mhc_cuda_records.zig` (18 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::{CudaRecord, NONE, Override};

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_mhc enter",
            symbol: "qwen35_mhc_enter",
            image: "qwen35_mhc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_mhc route",
            symbol: "qwen35_mhc_route",
            image: "qwen35_mhc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_mhc merge",
            symbol: "qwen35_mhc_merge",
            image: "qwen35_mhc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_mhc leave",
            symbol: "qwen35_mhc_leave",
            image: "qwen35_mhc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
];

/// nvcc 13.4's records: the tap with an optional residual, and the four mHC steps.
pub const CUDA_134: &[Override] = &[
    // Target tap with an optional residual when the final mHC step leaves the merged row in H.
    Override {
        name: "qwen35 tf_q35_tap",
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35_mhc enter",
        usage: [
            Usage {
                regs: 18,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 17,
                static_: 0,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35_mhc route",
        usage: [
            Usage {
                regs: 40,
                static_: 1068,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1068,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 1068,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 1068,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 1068,
                ..Usage::DEFAULT
            },
        ],
    },
    Override {
        name: "qwen35_mhc merge",
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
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
    },
    Override {
        name: "qwen35_mhc leave",
        usage: [
            Usage {
                regs: 22,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                ..Usage::DEFAULT
            },
        ],
    },
];
