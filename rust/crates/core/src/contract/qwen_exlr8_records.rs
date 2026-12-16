//! Raw HF MTP norm/rope preserves FP32 1+w; compiler resources remain pending
//! until a device build records them.
//!
//! Port of `zig/src/core/contract/qwen_exlr8_records.zig` (9 lines).

use crate::contract::limits::CudaLaunch;
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

pub const CUDA: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "tf_q36m_norm_rope_raw",
        symbol: "tf_q36m_norm_rope_raw",
        image: "qwen36_mtp",
        threads: 32,
        min_sm: 80,
        ..CudaLaunch::DEFAULT
    },
    usage: NONE,
    later_pending: true,
    ..CudaRecord::DEFAULT
}];
