//! Inkling 2's inkling2_ops, inkling2_rows images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
//!
//! Port of `zig/src/core/contract/inkling2_ops_records.zig` (43 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_embed",
            symbol: "tf_ink2_embed",
            image: "inkling2_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 21,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 19,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 19,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 22,
                static_: 128,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_mix",
            symbol: "tf_ink2_mix",
            image: "inkling2_ops",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 62,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 72,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_mix_roles",
            symbol: "tf_ink2_mix_roles",
            image: "inkling2_ops",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 64,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 64,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 74,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 74,
                static_: 45712,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_mix_rows",
            symbol: "tf_ink2_mix_rows",
            image: "inkling2_ops",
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_rowdot",
            symbol: "tf_ink2_rowdot",
            image: "inkling2_ops",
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
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_rowdot_stream",
            symbol: "tf_ink2_rowdot_stream",
            image: "inkling2_ops",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 78,
                static_: 24576,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 24576,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 86,
                static_: 24576,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 24576,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 24576,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_topk",
            symbol: "tf_ink2_topk",
            image: "inkling2_ops",
            threads: 512,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 24,
                static_: 384,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 384,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 23,
                static_: 384,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 384,
                bound: 512,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 384,
                bound: 512,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_conv",
            symbol: "tf_ink2_conv",
            image: "inkling2_ops",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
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
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 48,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_conv_rewind",
            symbol: "tf_ink2_conv_rewind",
            image: "inkling2_ops",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 34,
                static_: 0,
                bound: 128,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_softcap",
            symbol: "tf_ink2_softcap",
            image: "inkling2_ops",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 16,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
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
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_top1",
            symbol: "tf_ink2_top1",
            image: "inkling2_ops",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 13,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 16,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 18,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_race1",
            symbol: "tf_ink2_race1",
            image: "inkling2_ops",
            threads: 1024,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 19,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
                static_: 256,
                bound: 1024,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 20,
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_tobf",
            symbol: "tf_ink2_tobf",
            image: "inkling2_ops",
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_put_words",
            symbol: "tf_ink2_put_words",
            image: "inkling2_ops",
            threads: 128,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 10,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_rowdot_tiles",
            symbol: "tf_ink2_rowdot_tiles",
            image: "inkling2_rows",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 98,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 98,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 106,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_rowdot_tiles_bf16",
            symbol: "tf_ink2_rowdot_tiles_bf16",
            image: "inkling2_rows",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 97,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 97,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 97,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 95,
                static_: 24576,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged",
            symbol: "tf_ink2_rowdot_tiles_bf16_staged",
            image: "inkling2_rows",
            threads: 256,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 125,
                static_: 12288,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 12288,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 12288,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 12288,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 125,
                static_: 12288,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "inkling2 ops tf_ink2_prompt_tail",
            symbol: "tf_ink2_prompt_tail",
            image: "inkling2_rows",
            threads: 32,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 30,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 24,
                static_: 0,
                bound: 32,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn inkling_2_glue_every_launch_is_registered_once_and_qualifies() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
