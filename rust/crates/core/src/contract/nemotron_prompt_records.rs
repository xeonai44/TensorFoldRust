//! Nemotron's checkpoint prompt tiles, router tiles and share-sum glue launches' CUDA records, in registry.cuda.
//!
//! Port of `zig/src/core/contract/nemotron_prompt_records.zig` (21 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "router tf_nemo_router_tiles",
            symbol: "tf_nemo_router_tiles",
            image: "nemotron_route",
            threads: 256,
            dynamic: 40960,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 181,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 184,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 184,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 177,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "latent tf_super_combine_sums",
            symbol: "tf_super_combine_sums",
            image: "nemotron_latent",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "latent tf_super_moe_out_sums",
            symbol: "tf_super_moe_out_sums",
            image: "nemotron_latent",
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
            name: "ck tf_ck4_up_nvfp4_prompt",
            symbol: "tf_ck4_up_nvfp4_prompt",
            image: "ck_experts",
            threads: 256,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 114,
                static_: 46080,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ck tf_ck4_down_f32_prompt",
            symbol: "tf_ck4_down_f32_prompt",
            image: "ck_experts",
            threads: 256,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ck tf_ck4_down_sum_prompt",
            symbol: "tf_ck4_down_sum_prompt",
            image: "ck_experts",
            threads: 256,
            min_sm: 120,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 164,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 222,
                static_: 36864,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ck tf_ck8_128",
            symbol: "tf_ck8_128",
            image: "ck_lane",
            threads: 256,
            dynamic: 49152,
            opt_in: true,
            min_sm: 89,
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
                regs: 122,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "ck tf_ck8_128c cluster of 8",
            symbol: "tf_ck8_128c",
            image: "ck_lane",
            threads: 256,
            dynamic: 65536,
            cluster: 8,
            opt_in: true,
            min_sm: 90,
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
                regs: 58,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 104,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
