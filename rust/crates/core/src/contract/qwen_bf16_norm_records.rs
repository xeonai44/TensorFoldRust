//! A plain BF16 Qwen3.5 checkpoint's norms (qwen35.cu's _shift kernels):
//! nvcc 13.0's resources, later sets pending.
//!
//! Port of `zig/src/core/contract/qwen_bf16_norm_records.zig` (16 lines).
//! Upstream's comptime loop pairs each name with its thread count and usage;
//! the port writes the two records out.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "tf_q35_norm_shift",
            symbol: "tf_q35_norm_shift",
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
            name: "tf_q35_head_norm_shift",
            symbol: "tf_q35_head_norm_shift",
            image: "qwen35",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 16,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 16,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 16,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 16,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
