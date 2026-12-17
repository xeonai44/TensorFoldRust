//! Ripple's CUDA attention prep: one stream's rows, or each row at its own
//! position and stream; a warp a head.
//!
//! Port of `zig/src/core/contract/ricursive_prep_records.zig` (40 lines).
//! Upstream's walk also checks the launch against `registry.all_cuda`, whose
//! base table is still partial, so the port pins the declared thread count.

use crate::contract::limits::CudaLaunch;
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

/// Usage zero (no nvcc 13.0 record yet); nvcc 13.3's five-SM receipts are in
/// `measurements/pending_133.zig`.
pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_prep tf_rc_prep",
            symbol: "tf_rc_prep",
            image: "ricursive_prep",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ricursive_prep tf_rc_prep_rows",
            symbol: "tf_rc_prep_rows",
            image: "ricursive_prep",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn ricursive_prep_cuda_its_launches_are_at_the_kernels_256_threads() {
    for r in CUDA {
        assert_eq!(r.launch.threads, 256);
        assert_eq!(r.usage, NONE);
    }
}
