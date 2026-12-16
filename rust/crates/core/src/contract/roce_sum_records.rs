//! Flash Next's TP2 RoCE FP32 rank sum as roce_launch.zig launches it; five-SM usage as nvcc 13.0 compiles it.
//!
//! Port of `zig/src/core/contract/roce_sum_records.zig` (5 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "Flash Next TP2 roce_sum_f32",
        symbol: "roce_sum_f32",
        image: "roce_gather",
        threads: 512,
        min_sm: 80,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 32,
            static_: 0,
            bound: 512,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 512,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 512,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 512,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 512,
            ..Usage::DEFAULT
        },
    ],
    ..CudaRecord::DEFAULT
}];
