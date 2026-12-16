//! The opt-in two-stage prompt launch with its measured sm121 compiler
//! receipt; lower SMs remain inapplicable.
//!
//! Port of `zig/src/core/contract/qwen_prompt_stages2_records.zig` (21 lines).

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

/// Upstream's `measured`: no 13.0 record but the sm_121 slot.
const MEASURED: [Usage; SMS.len()] = {
    let mut usage = NONE;
    usage[4] = Usage {
        regs: 128,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    };
    usage
};

pub const CUDA: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "qmm_prefill 2x4 two-stage Qwen prompt",
        symbol: "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii",
        image: "qmm_prefill",
        threads: 256,
        dynamic: 41984,
        min_sm: 121,
        ..CudaLaunch::DEFAULT
    },
    usage: MEASURED,
    ..CudaRecord::DEFAULT
}];
