//! Actual launch geometry and the measured sm_121 live resource attributes.
//!
//! Port of `zig/src/core/contract/gb10_many_records.zig` (10 lines).

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

/// Upstream's `measured`: no recorded usage but the sm_121 slot.
const MEASURED: [Usage; SMS.len()] = {
    let mut usage = NONE;
    usage[4] = Usage {
        regs: 64,
        static_: 0,
        bound: 128,
        ..Usage::DEFAULT
    };
    usage
};

pub const RECORDS: &[CudaRecord] = &[CudaRecord {
    launch: CudaLaunch {
        name: "lane_gemv GB10 grouped decode and verify",
        symbol: "tf_lane_gemv_many",
        image: "lane_gemv",
        threads: 128,
        dynamic: 35328,
        min_sm: 121,
        ..CudaLaunch::DEFAULT
    },
    usage: MEASURED,
    ..CudaRecord::DEFAULT
}];
