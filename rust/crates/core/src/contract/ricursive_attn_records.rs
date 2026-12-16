//! Ripple's prompt attention on CUDA: window_attention.cu's two-heads-a-block instances, for kernel-contract-limits.
//!
//! Port of `zig/src/core/contract/ricursive_attn_records.zig` (14 lines).

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "window attention wattn_kernel<128, 8, 2, 8>",
            symbol: "_ZN16tf_window_prompt12wattn_kernelILi128ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifii",
            image: "window_attention",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "window attention tf_window_prompt_h2_pg",
            symbol: "tf_window_prompt_h2_pg",
            image: "window_attention",
            threads: 256,
            dynamic: 65536,
            opt_in: true,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 0,
                static_: 0,
                bound: 0,
                ..Usage::DEFAULT
            },
        ],
        ..CudaRecord::DEFAULT
    },
];

#[test]
fn ripple_s_prompt_attention_unmeasured_records_cannot_pass_a_compiled_resource_check() {
    use crate::contract::registry;
    for r in CUDA {
        assert_eq!(
            registry::check_cuda(std::slice::from_ref(r), true),
            crate::contract::limits::SMS.len()
        );
    }
}
