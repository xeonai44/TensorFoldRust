//! qwen35_kv8.cu's tf_q35_attn_rows8_w2_whole (TF_QWEN_DECODE_W2): five-SM usage as nvcc 13.0.88 compiles it.
//!
//! Port of `zig/src/core/contract/qwen_decode_w2_records.zig` (6 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "tf_q35_attn_rows8_w2_whole",
        symbol: "tf_q35_attn_rows8_w2_whole",
        image: "qwen35_kv8",
        threads: 128,
        min_sm: 120,
        ..CudaLaunch::DEFAULT
    },
    usage: [
        Usage {
            regs: 0,
            static_: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 0,
            static_: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 0,
            static_: 0,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 255,
            static_: 47360,
            bound: 128,
            ..Usage::DEFAULT
        },
        Usage {
            regs: 255,
            static_: 47360,
            bound: 128,
            ..Usage::DEFAULT
        },
    ],
    ..CudaRecord::DEFAULT
}];
