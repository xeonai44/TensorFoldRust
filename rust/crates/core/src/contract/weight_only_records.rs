//! Weight-only projections reserve 128 threads on Metal; nvcc 13.0 CUDA
//! resources are measured only on sm_121.
//!
//! Port of `zig/src/core/contract/weight_only_records.zig` (30 lines). The
//! comptime loops are expanded by hand: the CUDA receipts const-call
//! `measurements::qwen4_130_sm121::usage`.

use crate::contract::limits::{CudaLaunch, MetalLaunch};
use crate::contract::measurements::qwen4_130_sm121;
use crate::contract::registry_shared_attention::CudaRecord;

/// One projection record: its symbol and the registry name it is measured under.
const fn projection(symbol: &'static str, name: &'static str) -> CudaRecord {
    CudaRecord {
        launch: CudaLaunch {
            name,
            symbol,
            image: "qwen4_projection",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage(name),
        later_pending: true,
        ..CudaRecord::DEFAULT
    }
}

pub const CUDA: &[CudaRecord] = &[
    projection(
        "tf_qwen4_projection",
        "qwen4_projection tf_qwen4_projection",
    ),
    projection(
        "tf_qwen4_projection_bad_nan",
        "qwen4_projection tf_qwen4_projection_bad_nan",
    ),
    projection(
        "tf_qwen4_projection_bad_repeat",
        "qwen4_projection tf_qwen4_projection_bad_repeat",
    ),
    projection(
        "tf_qwen4_projection_bad_tail",
        "qwen4_projection tf_qwen4_projection_bad_tail",
    ),
    projection(
        "tf_qwen4_projection_bad_sums",
        "qwen4_projection tf_qwen4_projection_bad_sums",
    ),
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_gdn qwen4_gdn_chain",
            symbol: "qwen4_gdn_chain",
            image: "qwen4_gdn",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_gdn qwen4_gdn_chain"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

pub const METAL: &[MetalLaunch] = &[
    MetalLaunch {
        name: "weight-only tf_weight_only_projection",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "weight-only tf_weight_only_projection_bad_nan",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "weight-only tf_weight_only_projection_bad_repeat",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "weight-only tf_weight_only_projection_bad_tail",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "weight-only tf_weight_only_projection_bad_sums",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn weight_only_limits_unmeasured_cuda_compiles_never_count_as_a_pass() {
    use crate::contract::limits::SMS;
    use crate::contract::registry;
    use crate::contract::registry_shared_attention::NONE;
    for record in CUDA {
        assert_eq!(
            registry::check_cuda(std::slice::from_ref(record), true),
            SMS.len() - 1
        );
        let mut missing = *record;
        missing.usage = NONE;
        assert_eq!(
            registry::check_cuda(std::slice::from_ref(&missing), true),
            SMS.len()
        );
    }
    assert_eq!(registry::check_metal(METAL, false), 0);
}
