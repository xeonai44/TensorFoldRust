//! Exact K32 launch geometry is registered; unmeasured compiler resources
//! fail qualification until supplied.
//!
//! Port of `zig/src/core/contract/nvfp4_tile_pending.zig` (10 lines).

use crate::contract::limits::CudaLaunch;
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts_tile tf_nvfp4_tile_swiglu",
            symbol: "tf_nvfp4_tile_swiglu",
            image: "nvfp4_experts_tile",
            threads: 128,
            dynamic: 34816,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts_tile tf_nvfp4_tile_down_f32",
            symbol: "tf_nvfp4_tile_down_f32",
            image: "nvfp4_experts_tile",
            threads: 128,
            dynamic: 19200,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn k32_expert_tile_records_require_independent_compiler_measurements_on_every_served_sm() {
    use crate::contract::limits::SMS;
    use crate::contract::registry;
    for record in RECORDS {
        assert_eq!(
            registry::check_cuda(std::slice::from_ref(record), true),
            SMS.len()
        );
    }
}
