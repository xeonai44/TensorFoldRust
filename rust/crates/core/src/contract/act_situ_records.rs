//! act_rows' SiTU (tf_situ_rows, ERNIE 5.5's and Kimi K3's) launch records, at
//! the launcher's two block sizes.
//!
//! Port of `zig/src/core/contract/act_situ_records.zig` (10 lines).

use crate::contract::limits::{CudaLaunch, SMS, Usage};
use crate::contract::registry_shared_attention::CudaRecord;

/// Upstream's `situ_usage`.
const SITU_USAGE: [Usage; SMS.len()] = [
    Usage {
        regs: 35,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    },
    Usage {
        regs: 35,
        static_: 0,
        bound: 256,
        ..Usage::DEFAULT
    },
    Usage {
        regs: 35,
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
];

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_situ_rows",
            symbol: "tf_situ_rows",
            image: "act_rows",
            threads: 256,
            ..CudaLaunch::DEFAULT
        },
        usage: SITU_USAGE,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "act_rows tf_situ_rows, 16 rows or fewer",
            symbol: "tf_situ_rows",
            image: "act_rows",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: SITU_USAGE,
        ..CudaRecord::DEFAULT
    },
];
