//! Gate 5's records of plan_rows.hip's kernels: a multi-row launch's rows that score alone, and its slots' chunks.
//!
//! Port of `zig/src/core/contract/hip_records_score_rows.zig` (38 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_score_rows.zig:13  pub const records`.
pub const RECORDS: [Record; 4] = [
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_lone_score256_f16",
            symbol: "tf_plan_lone_score256_f16",
            image: "plan_rows",
            threads: 128,
            dynamic: 16384,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_lone_score256_bf16",
            symbol: "tf_plan_lone_score256_bf16",
            image: "plan_rows",
            threads: 128,
            dynamic: 16384,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 77,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_rows_score256_f16",
            symbol: "tf_plan_rows_score256_f16",
            image: "plan_rows",
            threads: 128,
            dynamic: 32768,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_rows_score256_bf16",
            symbol: "tf_plan_rows_score256_bf16",
            image: "plan_rows",
            threads: 128,
            dynamic: 32768,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 115,
                served: true,
                sgprs: 95,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
];
