//! prefill_attention_coop.cuh's launches (TF_QWEN_PROMPT_COOP): five-SM usage
//! as nvcc 13.0.88 compiles them.
//!
//! Port of `zig/src/core/contract/qwen_prompt_coop_records.zig` (23 lines).
//! Upstream builds each record through `coop(p, ch, paged, dynamic, regs)`
//! with comptime name and symbol formatting; the port writes the eight
//! expanded records.

use crate::contract::limits::{CudaLaunch, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

pub const RECORDS: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt coop P4 C2, whole window",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi4ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 54784,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 135,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 135,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 160,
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
            name: "prompt coop P4 C2, pages",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi4ELi2ELb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 54784,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 137,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 137,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 137,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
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
            name: "prompt coop P4 C3, whole window",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi4ELi3ELb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 384,
            dynamic: 65792,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 128,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 153,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 153,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt coop P4 C3, pages",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi4ELi3ELb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 384,
            dynamic: 65792,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 126,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 126,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 128,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 154,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt coop P2 C4, whole window",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi2ELi4ELb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 76288,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 182,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 182,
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
                regs: 206,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 206,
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
            name: "prompt coop P2 C4, pages",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi2ELi4ELb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 256,
            dynamic: 76288,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 183,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 183,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 180,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 212,
                static_: 0,
                bound: 256,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 212,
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
            name: "prompt coop P2 C6, whole window",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi2ELi6ELb0EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 384,
            dynamic: 98048,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "prompt coop P2 C6, pages",
            symbol: "_ZN25tf_prefill_attention_coop11coop_kernelILi2ELi6ELb1EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi",
            image: "prefill_attention",
            threads: 384,
            dynamic: 98048,
            opt_in: true,
            min_sm: 80,
            ..CudaLaunch::DEFAULT
        },
        usage: [
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 166,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
            Usage {
                regs: 168,
                static_: 0,
                bound: 384,
                ..Usage::DEFAULT
            },
        ],
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
