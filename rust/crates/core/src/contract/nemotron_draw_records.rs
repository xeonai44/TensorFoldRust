//! Nemotron's batched draw entries; usage from the full kernel contract on a GB10 (sm_80/86/89/120/121).
//!
//! Port of `zig/src/core/contract/nemotron_draw_records.zig` (9 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "cuda sample tf_draw_ids_rows",
            symbol: "tf_draw_ids_rows",
            image: "sample",
            threads: 1024,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 19504,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_nemo_gather_rows",
            symbol: "tf_nemo_gather_rows",
            image: "nemotron_ops",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_nemo_gather_last",
            symbol: "tf_nemo_gather_last",
            image: "nemotron_ops",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemotron_ops tf_nemo_scatter_rows",
            symbol: "tf_nemo_scatter_rows",
            image: "nemotron_ops",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 14,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
