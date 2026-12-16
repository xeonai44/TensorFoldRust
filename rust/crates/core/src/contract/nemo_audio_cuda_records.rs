//! Nemotron 3.5 Transcribe's audio encoder launches (nemo_audio.cu): its glue and head-64 attention.
//!
//! Port of `zig/src/core/contract/nemo_audio_cuda_records.zig` (24 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_mel",
            symbol: "tf_nemo_mel",
            image: "nemo_audio",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 34,
                static_: 2628,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 2628,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 42,
                static_: 2628,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 2628,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 2628,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_norm",
            symbol: "tf_nemo_norm",
            image: "nemo_audio",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 32,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 36,
                static_: 1024,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_qk",
            symbol: "tf_nemo_qk",
            image: "nemo_audio",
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
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_attn64",
            symbol: "tf_nemo_attn64",
            image: "nemo_audio",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 52,
                static_: 43264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 53,
                static_: 43264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 53,
                static_: 43264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 69,
                static_: 43264,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 69,
                static_: 43264,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_taps",
            symbol: "tf_nemo_taps",
            image: "nemo_audio",
            threads: 256,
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
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_relu",
            symbol: "tf_nemo_relu",
            image: "nemo_audio",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 8,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 8,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_preds",
            symbol: "tf_nemo_preds",
            image: "nemo_audio",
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
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 26,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 29,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "nemo_audio tf_nemo_fuse",
            symbol: "tf_nemo_fuse",
            image: "nemo_audio",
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
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 38,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 32,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn transcribe_audio_cuda_every_launch_is_in_the_live_registry_and_fits_every_sm() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
