//! GLM's L2 prefetch (TF_GLM_L2PF) from DeepSeek V4.1's l2pf and l2pace
//! sources: nvcc 13.0 resources.
//!
//! Port of `zig/src/core/contract/glm_l2pf_pending.zig` (13 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "l2pf _ZN6tfl2pf15segments_kernelILb1EEEvPKlij",
            symbol: "_ZN6tfl2pf15segments_kernelILb1EEEvPKlij",
            image: "l2pf",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "l2pace _ZN12dsv41_l2pace12paced_kernelEPKlijmm",
            symbol: "_ZN12dsv41_l2pace12paced_kernelEPKlijmm",
            image: "l2pace",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn glm_l2_prefetch_measured_13_0_launches_fit_their_physical_resource_limits() {
    use crate::contract::registry;
    for r in RECORDS {
        for u in r.usage {
            assert!(u.regs > 0);
        }
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
