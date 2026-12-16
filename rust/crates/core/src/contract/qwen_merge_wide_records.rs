//! qwen35.cu's tf_q35_attn_merge_wide (TF_QWEN_MERGE_WIDE): five-SM usage as nvcc 13.0.88 compiles it.
//!
//! Port of `zig/src/core/contract/qwen_merge_wide_records.zig` (6 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "qwen35 tf_q35_attn_merge_wide",
        symbol: "tf_q35_attn_merge_wide",
        image: "qwen35",
        threads: 256,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 32,
            static_: 512,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 512,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 40,
            static_: 512,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 35,
            static_: 512,
            bound: 256,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 35,
            static_: 512,
            bound: 256,
            ..Usage::DEFAULT
        },
    ],
    ..CudaRecord::DEFAULT
}];
