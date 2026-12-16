//! dots.mocr's CUDA glue and the dense engine's other launches: usage from nvcc 13.0 images for every SM.
//!
//! Port of `zig/src/core/contract/dots_mocr_cuda_records.zig` (16 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "dots_mocr tf_dots_qkv_rope",
            image: "dots_mocr",
            symbol: "tf_dots_qkv_rope",
            threads: 64,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "dots_mocr tf_dots_vision_rope",
            image: "dots_mocr",
            symbol: "tf_dots_vision_rope",
            threads: 64,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 0,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "dots_mocr tf_dots_patch_bias",
            image: "dots_mocr",
            symbol: "tf_dots_patch_bias",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 11,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 11,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 11,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "embed_rows tf_embed_rows_bf16",
            image: "embed_rows",
            symbol: "tf_embed_rows_bf16",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 14,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "lfm2 tf_lfm2_silu_mul",
            image: "lfm2",
            symbol: "tf_lfm2_silu_mul",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 19,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn dots_mocr_records_every_launch_fits_every_sm_by_its_measured_record() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
