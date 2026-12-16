//! Nemotron's pocket launches (nemotron_ops.cu): relu^2 up into act rows, down into the shared expert's slot.
//!
//! Port of `zig/src/core/contract/pocket_records.zig` (25 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_pocket_in",
            symbol: "tf_pocket_in",
            image: "nemotron_ops",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 31,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_pocket_in_rows",
            symbol: "tf_pocket_in_rows",
            image: "nemotron_ops",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 126,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_pocket_out",
            symbol: "tf_pocket_out",
            image: "nemotron_ops",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 256,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 256,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 63,
                static_: 256,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 256,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 256,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_pocket_out_rows",
            symbol: "tf_pocket_out_rows",
            image: "nemotron_ops",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 40,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 4096,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn pocket_cuda_every_launch_is_in_the_live_registry_and_fits_every_sm() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
