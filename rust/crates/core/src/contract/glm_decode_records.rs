//! New GLM decode launches: resource measurements remain required before
//! qualification.
//!
//! Port of `zig/src/core/contract/glm_decode_records.zig` (6 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "GLM decode roce_gather_post",
            symbol: "roce_gather_post",
            image: "roce_gather",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "GLM decode separate shared slot",
            symbol: "tf_glm_combine_shared",
            image: "glm_glue",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 34,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
