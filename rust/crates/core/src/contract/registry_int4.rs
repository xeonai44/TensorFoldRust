//! `fn_int4`'s launches: each SM's cubin usage from nvcc 13.0 (13.0.88), the
//! release compiler; 13.3's in `cuda_133`.
//!
//! Port of `zig/src/core/contract/int4_records.zig`. The comptime launch
//! helper is expanded by generator into literals.

use super::limits::Usage;
use super::registry_shared_attention::{CudaRecord, Override};
use crate::contract::limits::CudaLaunch;

/// The group AutoGPTQ stores and the kernel reads.
///
/// Upstream: `int4_records.zig:7  pub const group`.
pub const GROUP: usize = 128;
/// The prompt kernel's dynamic shared memory: 2 stages of (64 rows, 16 n8
/// tiles, one matrix).
///
/// Upstream: `int4_records.zig:9  pub const prompt_down_smem`.
pub const PROMPT_DOWN_SMEM: u32 = 49664;
/// The routed gate/up's: 3 stages of (64 rows, 16 n8 tiles, two matrices).
///
/// Upstream: `int4_records.zig:11  pub const prompt_gu_smem`.
pub const PROMPT_GU_SMEM: u32 = 99840;

/// Every instantiation the module resolves, each SM's usage from that SM's
/// cubin.
///
/// Upstream: `int4_records.zig:27  pub const records`.
pub fn records() -> [CudaRecord; 21] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 gate-up SwiGLU nt 1 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 gate-up SwiGLU nt 2 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 gate-up SwiGLU nt 4 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 246,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 246,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 246,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 gate-up SwiGLU nt 1 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 224,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 gate-up SwiGLU nt 2 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 gate-up SwiGLU nt 4 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down fp32 nt 1 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down fp32 nt 2 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi1ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down fp32 nt 4 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down fp32 nt 1 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 186,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 186,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down fp32 nt 2 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 225,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 225,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 225,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down fp32 nt 4 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi2ELi1ELi0ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down bf16 nt 1 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down bf16 nt 2 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down bf16 nt 4 mt 1",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi1ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down bf16 nt 1 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi1ELi2ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 189,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 189,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down bf16 nt 2 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi2ELi2ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 225,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 224,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 224,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 down bf16 nt 4 mt 2",
                symbol: "_ZN10tf_fn_int411int4_kernelILi128ELi4ELi2ELi1ELi3ELi4EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_iPvifi",
                image: "fn_int4",
                threads: 128,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 prompt down fp32",
                symbol: "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi1ELi0ELi2ELi4ELi2ELi4ELi2EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi",
                image: "fn_int4",
                threads: 256,
                dynamic: 49664,
                opt_in: true,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 148,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 prompt down bf16",
                symbol: "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi1ELi3ELi2ELi4ELi2ELi4ELi2EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi",
                image: "fn_int4",
                threads: 256,
                dynamic: 49664,
                opt_in: true,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 150,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "fn_int4 prompt gate-up SwiGLU",
                symbol: "_ZN10tf_fn_int418int4_prompt_kernelILi128ELi2ELi2ELi2ELi4ELi2ELi4ELi3EEEvPK13__nv_bfloat16iiPKjPK6__halfiiPKiSA_SA_Pvifi",
                image: "fn_int4",
                threads: 256,
                dynamic: 99840,
                opt_in: true,
                min_sm: 80,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 226,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// Upstream: `int4_records.zig:52  pub const cuda_133`.
pub fn cuda_133() -> [Override; 12] {
    [
        Override {
            name: "fn_int4 gate-up SwiGLU nt 1 mt 1",
            usage: [
                Usage {
                    regs: 141,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 141,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 141,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 gate-up SwiGLU nt 4 mt 1",
            usage: [
                Usage {
                    regs: 246,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 246,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 246,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 252,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 252,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 gate-up SwiGLU nt 1 mt 2",
            usage: [
                Usage {
                    regs: 226,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down fp32 nt 1 mt 1",
            usage: [
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down fp32 nt 2 mt 1",
            usage: [
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down fp32 nt 2 mt 2",
            usage: [
                Usage {
                    regs: 227,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 227,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 227,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down bf16 nt 1 mt 1",
            usage: [
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down bf16 nt 2 mt 1",
            usage: [
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 139,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down bf16 nt 1 mt 2",
            usage: [
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 187,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 187,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 down bf16 nt 2 mt 2",
            usage: [
                Usage {
                    regs: 227,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 227,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 227,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 prompt down fp32",
            usage: [
                Usage {
                    regs: 152,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 152,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 152,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "fn_int4 prompt down bf16",
            usage: [
                Usage {
                    regs: 152,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 152,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 152,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the tables and the expanded helper.
    #[test]
    fn the_int4_records_are_whole() {
        let records = records();
        assert_eq!(records.len(), 21);
        assert_eq!(records[0].launch.name, "fn_int4 gate-up SwiGLU nt 1 mt 1");
        assert_eq!(records[0].launch.image, "fn_int4");
        assert_eq!(records[0].launch.threads, 128);
        assert_eq!(records[0].launch.min_sm, 80);
        assert!(
            records
                .iter()
                .all(|r| r.launch.symbol.starts_with("_ZN10tf_fn_int4"))
        );
        let prompts: Vec<u32> = records
            .iter()
            .filter(|r| r.launch.name.starts_with("fn_int4 prompt"))
            .map(|r| r.launch.dynamic)
            .collect();
        assert_eq!(prompts, [49664, 49664, 99840]);
        assert_eq!(cuda_133().len(), 12);
    }
}
