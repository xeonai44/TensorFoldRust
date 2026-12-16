//! tf_exl3_plan_finish_after: nvcc 13.0's usage; 13.2 pending, 13.3 in
//! measurements/pending_133.zig.
//!
//! Port of `zig/src/core/contract/exl3_finish_records.zig` (9 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "exl3_experts tf_exl3_plan_finish_after",
        symbol: "tf_exl3_plan_finish_after",
        image: "exl3_experts",
        threads: 32,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 40,
            static_: 0,
            bound: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 0,
            bound: 0,
            ..Usage::DEFAULT
        },
    ],
    later_pending: true,
    ..CudaRecord::DEFAULT
}];
