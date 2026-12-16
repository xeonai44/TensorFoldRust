//! Dory nvcc 13.0.88 receipts cover all five SMs; later compiler selection remains independent.
//!
//! Port of `zig/src/core/contract/dory_cuda_records.zig` (25 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_l2_rows",
            symbol: "tf_l2_rows",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "norms tf_slerp_rows",
            symbol: "tf_slerp_rows",
            image: "norms",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 113,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 113,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 113,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 113,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 113,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qk_rows tf_qk_rows_l2 at dim 256",
            symbol: "tf_qk_rows_l2",
            image: "qk_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 64,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_gate_l2_rows",
            symbol: "tf_gate_l2_rows",
            image: "act_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 107,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 109,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_swiglu_l2_rows",
            symbol: "tf_swiglu_l2_rows",
            image: "act_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 109,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 118,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 121,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 121,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "dense rows tf_dense_rows_scaled_1",
            symbol: "tf_dense_rows_scaled_1",
            image: "dense_rows",
            threads: 256,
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
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "dense rows tf_dense_rows_scaled_4",
            symbol: "tf_dense_rows_scaled_4",
            image: "dense_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 45,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 45,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "dense rows tf_dense_rows_scaled_16",
            symbol: "tf_dense_rows_scaled_16",
            image: "dense_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 79,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "dense rows tf_dense_rows_scaled_32",
            symbol: "tf_dense_rows_scaled_32",
            image: "dense_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 127,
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
                regs: 127,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn dory_five_sm_receipts_do_not_qualify_later_compilers() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
