//! Inkling 2's DSpark drafter launches: every SM's compile records (nvcc 13.0, 13.2, 13.3).
//!
//! Port of `zig/src/core/contract/inkling2_dspark_records.zig` (30 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_mix",
            symbol: "tf_ink2_dsp_mix",
            image: "inkling2_dspark",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_addnorm",
            symbol: "tf_ink2_dsp_addnorm",
            image: "inkling2_dspark",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 128,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_qk",
            symbol: "tf_ink2_dsp_qk",
            image: "inkling2_dspark",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_attn",
            symbol: "tf_ink2_dsp_attn",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 67,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 69,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 69,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 46,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_merge",
            symbol: "tf_ink2_dsp_merge",
            image: "inkling2_dspark",
            threads: 128,
            min_sm: 80,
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
                regs: 39,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_swiglu_rows_expf (Inkling 2 DSpark)",
            symbol: "tf_swiglu_rows_expf",
            image: "act_rows",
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
                regs: 33,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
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
            name: "inkling2 dspark tf_ink2_dsp_ctx",
            symbol: "tf_ink2_dsp_ctx",
            image: "inkling2_dspark",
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
                regs: 47,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 47,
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
            name: "inkling2 dspark tf_ink2_dsp_rnn",
            symbol: "tf_ink2_dsp_rnn",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_vocab",
            symbol: "tf_ink2_dsp_vocab",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 21,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_pick_merge",
            symbol: "tf_ink2_dsp_pick_merge",
            image: "inkling2_dspark",
            threads: 32,
            min_sm: 80,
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
            name: "inkling2 dspark tf_ink2_dsp_qk_many",
            symbol: "tf_ink2_dsp_qk_many",
            image: "inkling2_dspark",
            threads: 64,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 128,
                bound: 64,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_attn_many",
            symbol: "tf_ink2_dsp_attn_many",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 75,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 76,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 57,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 57,
                static_: 48192,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_merge_many",
            symbol: "tf_ink2_dsp_merge_many",
            image: "inkling2_dspark",
            threads: 128,
            min_sm: 80,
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
                regs: 36,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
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
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_ctx_many",
            symbol: "tf_ink2_dsp_ctx_many",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
                regs: 48,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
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
            name: "inkling2 dspark tf_ink2_dsp_rnn_many",
            symbol: "tf_ink2_dsp_rnn_many",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_pick_many",
            symbol: "tf_ink2_dsp_pick_many",
            image: "inkling2_dspark",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 23,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 25,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 dspark tf_ink2_dsp_vocab_rows",
            symbol: "tf_ink2_dsp_vocab_rows",
            image: "inkling2_dspark",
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
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 33,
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
            name: "inkling2 dspark tf_ink2_dsp_pick_rows",
            symbol: "tf_ink2_dsp_pick_rows",
            image: "inkling2_dspark",
            threads: 32,
            min_sm: 80,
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
            name: "inkling2 dspark tf_ink2_mini_tap",
            symbol: "tf_ink2_mini_tap",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 12,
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
            name: "inkling2 dspark tf_ink2_mini_hidden",
            symbol: "tf_ink2_mini_hidden",
            image: "inkling2_dspark",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 30,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 39,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 31,
                static_: 5120,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
