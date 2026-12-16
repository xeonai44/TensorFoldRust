//! Inkling 2's expert and vision launches: every SM's compile records (nvcc 13.0, 13.2, 13.3).
//!
//! Port of `zig/src/core/contract/inkling2_experts_records.zig` (38 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_experts tf_ink2x_group",
            symbol: "tf_ink2x_group",
            image: "inkling2_experts",
            threads: 1024,
            dynamic: 27648,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
                static_: 144,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 144,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 144,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 144,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 144,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_experts tf_ink2x_rows",
            symbol: "tf_ink2x_rows",
            image: "inkling2_experts",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 156,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 156,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 144,
                static_: 32832,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_experts tf_ink2x_wide",
            symbol: "tf_ink2x_wide",
            image: "inkling2_experts",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 167,
                static_: 4224,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 165,
                static_: 4224,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 165,
                static_: 4224,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 4224,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 4224,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_grouped_wide_2 (Inkling 2)",
            symbol: "tf_exl3_grouped_wide_2",
            image: "exl3_experts",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 32896,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 32896,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 32896,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 140,
                static_: 32896,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 140,
                static_: 32896,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "exl3_experts tf_exl3_gateup_capped (Inkling 2)",
            symbol: "tf_exl3_gateup_capped",
            image: "exl3_experts",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 38,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_vision tf_ink2v_embed",
            symbol: "tf_ink2v_embed",
            image: "inkling2_vision",
            threads: 256,
            min_sm: 80,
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
                regs: 39,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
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
            name: "inkling2_vision tf_ink2v_rope",
            symbol: "tf_ink2v_rope",
            image: "inkling2_vision",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            Usage {
                regs: 20,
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
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "vit tf_vit_pointwise_gamma (Inkling 2)",
            symbol: "tf_vit_pointwise_gamma",
            image: "vit",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_modelopt tf_ink2moe_plan",
            symbol: "tf_ink2moe_plan",
            image: "inkling2_modelopt",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 44,
                static_: 2048,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 2048,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 2048,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 2048,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 44,
                static_: 2048,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_modelopt tf_ink2moe_up",
            symbol: "tf_ink2moe_up",
            image: "inkling2_modelopt",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 96,
                static_: 5120,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 5120,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 96,
                static_: 5120,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 5120,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 111,
                static_: 5120,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_modelopt tf_ink2moe_prompt_up",
            symbol: "tf_ink2moe_prompt_up",
            image: "inkling2_modelopt",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 230,
                static_: 47104,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 230,
                static_: 47104,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 230,
                static_: 47104,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 245,
                static_: 47104,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 245,
                static_: 47104,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_modelopt tf_ink2moe_act",
            symbol: "tf_ink2moe_act",
            image: "inkling2_modelopt",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 17,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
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
            name: "inkling2_modelopt tf_ink2moe_combine",
            symbol: "tf_ink2moe_combine",
            image: "inkling2_modelopt",
            threads: 256,
            min_sm: 80,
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
            Usage {
                regs: 27,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 27,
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
            name: "inkling2_loop_math tf_ink2_loop_ar",
            symbol: "tf_ink2_loop_ar",
            image: "inkling2_loop_math",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 656,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 656,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 656,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 656,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 656,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_messages",
            symbol: "tf_ink2_loop_messages",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 272,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_gate",
            symbol: "tf_ink2_loop_gate",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 392,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 392,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 392,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 392,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 392,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_gate_down",
            symbol: "tf_ink2_loop_gate_down",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 22,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_gate_down_roles",
            symbol: "tf_ink2_loop_gate_down_roles",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 20,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 264,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_gate_up",
            symbol: "tf_ink2_loop_gate_up",
            image: "inkling2_loop_math",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 100,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_gate_up_roles",
            symbol: "tf_ink2_loop_gate_up_roles",
            image: "inkling2_loop_math",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 100,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 105,
                static_: 2048,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_project_qkv",
            symbol: "tf_ink2_loop_project_qkv",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 35,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 2048,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_project_qkv_prompt",
            symbol: "tf_ink2_loop_project_qkv_prompt",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 81,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 79,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_qkv_rows1",
            symbol: "tf_ink2_loop_qkv_rows1",
            image: "inkling2_loop_math",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 4736,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 4736,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 4736,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 4736,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 4736,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_qkv_rows4",
            symbol: "tf_ink2_loop_qkv_rows4",
            image: "inkling2_loop_math",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 5120,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 5120,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 5120,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 5120,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 90,
                static_: 5120,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_qkv_rows16",
            symbol: "tf_ink2_loop_qkv_rows16",
            image: "inkling2_loop_math",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 90,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 88,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 103,
                static_: 6656,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_round_bf16",
            symbol: "tf_ink2_loop_round_bf16",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 10,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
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
            name: "inkling2_loop_math tf_ink2_loop_gate_down_prompt",
            symbol: "tf_ink2_loop_gate_down_prompt",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 60,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 66,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 66,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2_loop_math tf_ink2_loop_gate_down_prompt_roles",
            symbol: "tf_ink2_loop_gate_down_prompt_roles",
            image: "inkling2_loop_math",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 60,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 66,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 66,
                static_: 45088,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
