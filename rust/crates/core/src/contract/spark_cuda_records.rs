//! Spark2.5's CUDA launch records: act_rows' head gate and exact GELU, at
//! each launcher's two block sizes.
//!
//! Port of `zig/src/core/contract/spark_cuda_records.zig` (13 lines).

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

/// Upstream's `gate_usage`.
const GATE_USAGE: [Usage; SMS.len()] = [Usage {
    regs: 25,
    static_: 0,
    bound: 256,
    ..Usage::DEFAULT
}; SMS.len()];

/// Upstream's `gelu_usage`.
const GELU_USAGE: [Usage; SMS.len()] = [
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
    Usage {
        regs: 29,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    },
    Usage {
        regs: 32,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    },
    Usage {
        regs: 32,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    },
];

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_head_gate_rows",
            symbol: "tf_head_gate_rows",
            image: "act_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: GATE_USAGE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_head_gate_rows, 16 rows or fewer",
            symbol: "tf_head_gate_rows",
            image: "act_rows",
            threads: 64,
            ..CudaLaunch::DEFAULT
        },
        usage: GATE_USAGE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_gelu_erf_rows",
            symbol: "tf_gelu_erf_rows",
            image: "act_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: GELU_USAGE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_gelu_erf_rows, 16 rows or fewer",
            symbol: "tf_gelu_erf_rows",
            image: "act_rows",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: GELU_USAGE,
        ..CudaRecord::DEFAULT
    },
];
