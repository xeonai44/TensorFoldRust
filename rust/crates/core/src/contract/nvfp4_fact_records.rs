//! tf_nvfp4_fact_* and the decode CTAs (nvfp4_experts.cu): nvcc 13.0.88 cubins, sm_80/86/89/120a/121a.
//!
//! Port of `zig/src/core/contract/nvfp4_fact_records.zig` (29 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts tf_nvfp4_fact_swiglu",
            symbol: "tf_nvfp4_fact_swiglu",
            image: "nvfp4_experts",
            threads: 128,
            dynamic: 34816,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 249,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 249,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 255,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts tf_nvfp4_fact_down_f32",
            symbol: "tf_nvfp4_fact_down_f32",
            image: "nvfp4_experts",
            threads: 256,
            dynamic: 34816,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 185,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 186,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 178,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 141,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 141,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode waves gate-up",
            symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 128,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 101,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 134,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 130,
                static_: 34816,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode waves down f32",
            symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 128,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 79,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 82,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 101,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 108,
                static_: 25600,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode half gate-up",
            symbol: "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 128,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 85,
                static_: 26624,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 26624,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 26624,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 94,
                static_: 26624,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode gate-up, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 103,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 139,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 127,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode down f32, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode down bf16, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi3ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode up relu2, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi1ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 102,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode waves gate-up, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 103,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 140,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 8704,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 124,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode waves down f32, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 80,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6400,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 92,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nvfp4_experts decode half gate-up, 1 warp",
            symbol: "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            image: "nvfp4_experts",
            threads: 32,
            dynamic: 0,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 85,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 87,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 93,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];
