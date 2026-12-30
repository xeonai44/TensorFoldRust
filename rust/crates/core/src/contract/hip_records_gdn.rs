//! Gate 5's records of the DeltaNet launches (recurrence/gated_delta.hip, ops/linear.hpp).
//!
//! Port of `zig/src/core/contract/hip_records_gdn.zig` (23 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_gdn.zig:4  pub const records`.
pub const RECORDS: [Record; 2] = [
    Record {
        launch: HipLaunch {
            name: "DeltaNet tf_gdn_prompt_128",
            symbol: "tf_gdn_prompt_128",
            image: "gated_delta",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 173,
                served: true,
                sgprs: 40,
                lds: 20608,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 183,
                served: true,
                sgprs: 40,
                lds: 20608,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 183,
                served: true,
                sgprs: 38,
                lds: 20608,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 183,
                served: true,
                sgprs: 38,
                lds: 20608,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "DeltaNet tf_gdn_prompt_prep",
            symbol: "tf_gdn_prompt_prep",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 90,
                served: true,
                sgprs: 59,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 90,
                served: true,
                sgprs: 59,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 90,
                served: true,
                sgprs: 59,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 90,
                served: true,
                sgprs: 60,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];
