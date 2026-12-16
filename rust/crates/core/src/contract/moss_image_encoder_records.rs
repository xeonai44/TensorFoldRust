//! MOSS-Image's prompt encoder launches (moss_image_encoder.cu): geometry recorded; all nine usages measured.
//!
//! Port of `zig/src/core/contract/moss_image_encoder_records.zig` (13 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_norm",
            symbol: "tf_me_norm",
            image: "moss_image_encoder",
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
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_head",
            symbol: "tf_me_head",
            image: "moss_image_encoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_attention",
            symbol: "tf_me_attention",
            image: "moss_image_encoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_gate",
            symbol: "tf_me_gate",
            image: "moss_image_encoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 15,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 15,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 15,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 15,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_silu_mul",
            symbol: "tf_me_silu_mul",
            image: "moss_image_encoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 15,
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
            name: "moss image encoder tf_me_conv",
            symbol: "tf_me_conv",
            image: "moss_image_encoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
                regs: 22,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_gdn_prep",
            symbol: "tf_me_gdn_prep",
            image: "moss_image_encoder",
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
                regs: 31,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_gdn",
            symbol: "tf_me_gdn",
            image: "moss_image_encoder",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 255,
                static_: 1024,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 1024,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 1024,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 1024,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 1024,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "moss image encoder tf_me_gated_norm",
            symbol: "tf_me_gated_norm",
            image: "moss_image_encoder",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
