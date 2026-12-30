//! Gate 5's records of plan_rows.hip's values kernels: a multi-row launch's rows applied alone, and its slots' chunks.
//!
//! Port of `zig/src/core/contract/hip_records_apply_rows.zig` (38 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_apply_rows.zig:13  pub const records`.
pub const RECORDS: [Record; 4] = [
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_lone_apply_f16",
            symbol: "tf_plan_lone_apply_f16",
            image: "plan_rows",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_lone_apply_bf16",
            symbol: "tf_plan_lone_apply_bf16",
            image: "plan_rows",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_rows_apply_f16",
            symbol: "tf_plan_rows_apply_f16",
            image: "plan_rows",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 61,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 61,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 61,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 60,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_rows_apply_bf16",
            symbol: "tf_plan_rows_apply_bf16",
            image: "plan_rows",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 61,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 61,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 61,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 81,
                served: true,
                sgprs: 60,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];
