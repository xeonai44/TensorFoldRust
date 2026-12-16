//! MOSS-Image's image decoder launches (moss_image_decoder.cu): geometry recorded; thirteen usages measured.
//!
//! Port of `zig/src/core/contract/moss_image_decoder_records.zig` (34 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_unpack",
            symbol: "tf_md_unpack",
            image: "moss_image_decoder",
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
                regs: 14,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_gemm",
            symbol: "tf_md_gemm",
            image: "moss_image_decoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 62,
                static_: 8512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 8512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 8512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 59,
                static_: 8512,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 59,
                static_: 8512,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_conv3x3",
            symbol: "tf_md_conv3x3",
            image: "moss_image_decoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 57,
                static_: 29952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 29952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 70,
                static_: 29952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 29952,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 55,
                static_: 29952,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_group_part 32 channels",
            symbol: "tf_md_group_part",
            image: "moss_image_decoder",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_group_part 96 channels",
            symbol: "tf_md_group_part",
            image: "moss_image_decoder",
            threads: 96,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_group_part 192 channels",
            symbol: "tf_md_group_part",
            image: "moss_image_decoder",
            threads: 192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_group_part 384 channels",
            symbol: "tf_md_group_part",
            image: "moss_image_decoder",
            threads: 384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 25,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 1536,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_group_finish",
            symbol: "tf_md_group_finish",
            image: "moss_image_decoder",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 31,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_norm 32 channels",
            symbol: "tf_md_norm",
            image: "moss_image_decoder",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_norm 96 channels",
            symbol: "tf_md_norm",
            image: "moss_image_decoder",
            threads: 96,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_norm 192 channels",
            symbol: "tf_md_norm",
            image: "moss_image_decoder",
            threads: 192,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_norm 384 channels",
            symbol: "tf_md_norm",
            image: "moss_image_decoder",
            threads: 384,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image decoder tf_md_softmax",
            symbol: "tf_md_softmax",
            image: "moss_image_decoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 27,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
