//! w4a8_prefill.cu's smaller prompt tiles (TF_QWEN_INT8_TILES): five-SM
//! usage as nvcc 13.0.88 compiles them.
//!
//! Port of `zig/src/core/contract/qwen_int8_tiles_records.zig` (15 lines).
//! Upstream builds each record through `tile(symbol, threads, dynamic,
//! regs)`; the port writes the three expanded records.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

/// One tile: its symbol, threads, dynamic bytes and per-SM registers.
const fn tile(symbol: &'static str, threads: u32, dynamic: u32, regs: [u32; 5]) -> CudaRecord {
    let mut usage = [Usage::DEFAULT; 5];
    let mut i = 0;
    while i < 5 {
        usage[i] = Usage {
            regs: regs[i],
            static_: 0,
            bound: threads,
            ..Usage::DEFAULT
        };
        i += 1;
    }
    CudaRecord {
        launch: CudaLaunch {
            name: symbol,
            symbol,
            image: "w4a8_prefill",
            threads,
            dynamic,
            ..CudaLaunch::DEFAULT
        },
        usage,
        later_pending: true,
        ..CudaRecord::DEFAULT
    }
}

pub const RECORDS: &[CudaRecord] = &[
    tile("tf_w4a8_prefill_m64", 256, 36864, [147, 147, 147, 125, 125]),
    tile("tf_w4a8_prefill_m32", 256, 27648, [118, 118, 118, 76, 76]),
    tile("tf_w4a8_prefill_m16", 128, 13824, [96, 96, 96, 72, 72]),
];
