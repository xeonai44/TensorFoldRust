//! GLM E4M3 latent cache resources from nvcc 13.0; numerical device gates
//! remain separate.
//!
//! Port of `zig/src/core/contract/glm_kv_pending.zig` (14 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_lat_write_fp8",
            symbol: "tf_glm_lat_write_fp8",
            image: "glm_glue",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_chunks_16_fp8",
            symbol: "tf_glm_chunks_16_fp8",
            image: "glm_glue",
            threads: 256,
            dynamic: 83328,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "glm_glue tf_glm_chunks_32_fp8",
            symbol: "tf_glm_chunks_32_fp8",
            image: "glm_glue",
            threads: 256,
            dynamic: 101120,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 130,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 130,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn glm_fp8_kv_measured_13_0_launches_fit_their_physical_resource_limits() {
    use crate::contract::registry;
    for r in RECORDS {
        for u in r.usage {
            assert!(u.regs > 0);
        }
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
