//! Routed Qwen4 kernels in the HC image. Their five-SM receipts are specific
//! to nvcc 13.0.
//!
//! Port of `zig/src/core/contract/qwen4_moe_records.zig` (20 lines). Upstream
//! builds each record through `record(symbol, threads)`; the port writes the
//! eleven expanded records (no measured usage yet, later releases pending).

use crate::contract::limits::CudaLaunch;
use crate::contract::registry_shared_attention::{CudaRecord, NONE};

pub const CUDA: &[CudaRecord] = &[
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_exlr8_jobs",
            symbol: "q4_exlr8_jobs",
            image: "qwen4_hc",
            threads: 32,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_route",
            symbol: "q4_route",
            image: "qwen4_hc",
            threads: 1,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_route_bad_nan",
            symbol: "q4_route_bad_nan",
            image: "qwen4_hc",
            threads: 1,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_route_bad_repeat",
            symbol: "q4_route_bad_repeat",
            image: "qwen4_hc",
            threads: 1,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_route_bad_tail",
            symbol: "q4_route_bad_tail",
            image: "qwen4_hc",
            threads: 1,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_route_bad_sums",
            symbol: "q4_route_bad_sums",
            image: "qwen4_hc",
            threads: 1,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_mix",
            symbol: "q4_mix",
            image: "qwen4_hc",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_mix_bad_nan",
            symbol: "q4_mix_bad_nan",
            image: "qwen4_hc",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_mix_bad_repeat",
            symbol: "q4_mix_bad_repeat",
            image: "qwen4_hc",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_mix_bad_tail",
            symbol: "q4_mix_bad_tail",
            image: "qwen4_hc",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
    CudaRecord {
        launch: CudaLaunch {
            name: "qwen4_hc q4_mix_bad_sums",
            symbol: "q4_mix_bad_sums",
            image: "qwen4_hc",
            threads: 128,
            ..CudaLaunch::DEFAULT
        },
        usage: NONE,
        later_pending: true,
        ..CudaRecord::DEFAULT
    },
];
