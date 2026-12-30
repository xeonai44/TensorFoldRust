//! Gate 5's records of a drafter's tap writes (plan.hip's tf_plan_tap for round rows, tf_tap_rows for prompt rows).
//!
//! Port of `zig/src/core/contract/hip_records_tap.zig` (23 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_tap.zig:4  pub const records`.
pub const RECORDS: [Record; 2] = [
    Record {
        launch: HipLaunch {
            name: "drafter tap tf_plan_tap",
            symbol: "tf_plan_tap",
            image: "plan",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 14,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 29,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "drafter tap tf_tap_rows",
            symbol: "tf_tap_rows",
            image: "plan",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 24,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 24,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 24,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 26,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];
