//! Gate 5's record of the decode tail (decode.hip: tf_tail): a row a block of 512 threads, the row held in LDS.
//!
//! Port of `zig/src/core/contract/hip_records_tail.zig` (12 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_tail.zig:4  pub const records`.
pub const RECORDS: [Record; 1] = [Record {
    launch: HipLaunch {
        name: "decode tail tf_tail",
        symbol: "tf_tail",
        image: "decode",
        threads: 512,
        dynamic: 0,
        symbols: None,
    },
    usage: [
        HipUsage {
            vgprs: 125,
            served: true,
            sgprs: 58,
            lds: 32832,
            private: 0,
            bound: 512,
            wave: 32,
        },
        HipUsage {
            vgprs: 120,
            served: true,
            sgprs: 58,
            lds: 32832,
            private: 0,
            bound: 512,
            wave: 32,
        },
        HipUsage {
            vgprs: 120,
            served: true,
            sgprs: 58,
            lds: 32832,
            private: 0,
            bound: 512,
            wave: 32,
        },
        HipUsage {
            vgprs: 120,
            served: true,
            sgprs: 58,
            lds: 32832,
            private: 0,
            bound: 512,
            wave: 32,
        },
    ],
}];
