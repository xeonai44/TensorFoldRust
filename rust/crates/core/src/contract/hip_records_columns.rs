//! Recorded launch resources for the BF16 column operators on each served HIP architecture.
//!
//! Port of `zig/src/core/contract/hip_records_columns.zig` (23 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_columns.zig:4  pub const records`.
pub const RECORDS: [Record; 2] = [
    Record {
        launch: HipLaunch {
            name: "BF16 column multiply",
            symbol: "tf_columns_mul_bf16",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 21,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 21,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 21,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 23,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "BF16 column fill",
            symbol: "tf_columns_fill_bf16",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 12,
                served: true,
                sgprs: 21,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 12,
                served: true,
                sgprs: 21,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 12,
                served: true,
                sgprs: 21,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 12,
                served: true,
                sgprs: 23,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];
