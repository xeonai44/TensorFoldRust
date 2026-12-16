//! Looped Qwen3.8 adapter-glue launches; nvcc 13.0 resources are in
//! measurements/main_130.zig, later releases pending.
//!
//! Port of `zig/src/core/contract/loop_cuda_records.zig` (11 lines).

use crate::contract::limits::CudaLaunch;
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_loop down",
            symbol: "qwen35_loop_down",
            image: "qwen35_loop",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_loop entry",
            symbol: "qwen35_loop_entry",
            image: "qwen35_loop",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_loop mix",
            symbol: "qwen35_loop_mix",
            image: "qwen35_loop",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_loop lora down",
            symbol: "qwen35_loop_lora_down",
            image: "qwen35_loop",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_loop sum",
            symbol: "qwen35_loop_sum",
            image: "qwen35_loop",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen35_loop lora up",
            symbol: "qwen35_loop_lora_up",
            image: "qwen35_loop",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        ..CudaRecord::DEFAULT
    },
];
