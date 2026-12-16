//! LFM2.5-24B-A2B's CUDA records: the 3-tap liquid conv and commit, its route, head-64 paged attention, every SM.
//!
//! Port of `zig/src/core/contract/lfm2_moe_cuda_records.zig` (24 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "liquid_conv tf_liquid_conv_3",
            image: "lfm2_moe",
            symbol: "tf_liquid_conv_3",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 28,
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
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 28,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "liquid_conv tf_liquid_commit_3",
            image: "lfm2_moe",
            symbol: "tf_liquid_commit_3",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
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
            name: "lfm2_moe tf_lfm2m_route",
            image: "lfm2_moe",
            symbol: "tf_lfm2m_route",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 55,
                static_: 34816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 34816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 50,
                static_: 34816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 58,
                static_: 34816,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 59,
                static_: 34816,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "paging tf_paged_attn_chunk_segs_64",
            image: "nemotron_attention",
            symbol: "tf_paged_attn_chunk_segs_64",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 48,
                static_: 25088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 25088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 78,
                static_: 25088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 25088,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 80,
                static_: 25088,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "paging tf_paged_attn_merge_segs_64",
            image: "nemotron_attention",
            symbol: "tf_paged_attn_merge_segs_64",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 32,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 40,
                static_: 4096,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "paging pattn64",
            image: "prefill_attention",
            symbol: "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix",
            threads: 256,
            dynamic: 32768,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 148,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 148,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 148,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 164,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn lfm2_5_24b_a2b_records_every_launch_fits_every_sm_by_its_measured_record() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(registry::check_cuda(std::slice::from_ref(r), true), 0);
    }
}
