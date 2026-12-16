//! Scalar HC activations reserve 256 threads; nvcc 13.0 CUDA resources are
//! measured only on sm_121.
//!
//! Port of `zig/src/core/contract/hc_activation_records.zig` (17 lines). The
//! two comptime loops are expanded by hand: the CUDA receipts const-call
//! `measurements::qwen4_130_sm121::usage`.

use crate::contract::limits::{CudaLaunch, MetalLaunch};
use crate::contract::measurements::qwen4_130_sm121;
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_activation",
            symbol: "qwen4_hc_activation",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_activation_bad_nan",
            symbol: "qwen4_hc_activation_bad_nan",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation_bad_nan"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_activation_bad_repeat",
            symbol: "qwen4_hc_activation_bad_repeat",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation_bad_repeat"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_activation_bad_tail",
            symbol: "qwen4_hc_activation_bad_tail",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_activation_bad_tail"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_pointwise",
            symbol: "qwen4_hc_pointwise",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_pointwise_bad_nan",
            symbol: "qwen4_hc_pointwise_bad_nan",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise_bad_nan"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_pointwise_bad_repeat",
            symbol: "qwen4_hc_pointwise_bad_repeat",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise_bad_repeat"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc qwen4_hc_pointwise_bad_tail",
            symbol: "qwen4_hc_pointwise_bad_tail",
            image: "qwen4_hc",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: qwen4_130_sm121::usage("qwen4_hc qwen4_hc_pointwise_bad_tail"),
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

pub const METAL: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hc-activation qwen4_hc_activation",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-activation qwen4_hc_activation_bad_nan",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-activation qwen4_hc_activation_bad_repeat",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-activation qwen4_hc_activation_bad_tail",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-pointwise qwen4_hc_pointwise",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-pointwise qwen4_hc_pointwise_bad_nan",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-pointwise qwen4_hc_pointwise_bad_repeat",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hc-pointwise qwen4_hc_pointwise_bad_tail",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn hc_activation_launches_keep_their_sm_121_receipts_and_fit_every_apple_family() {
    use crate::contract::limits::Usage;
    use crate::contract::registry;
    for r in CUDA {
        assert!(r.later_pending);
        assert!(r.usage[..4].iter().all(|u| *u == Usage::DEFAULT));
        assert!(r.usage[4].regs > 0);
    }
    assert_eq!(registry::check_metal(METAL, true), 0);
}
