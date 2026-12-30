//! Gate 5's records of DeepSeek-V4.1's indexer top-512 on HIP (deepseek_v41/topk512.hip's tf_dsv41_topk512).
//!
//! Port of `zig/src/core/contract/hip_records_dsv41.zig` (18 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_dsv41.zig:15  pub const records`.
pub const RECORDS: [Record; 1] = [Record {
    launch: HipLaunch {
        name: "dsv41 tf_dsv41_topk512",
        symbol: "tf_dsv41_topk512",
        image: "dsv41",
        threads: 1024,
        dynamic: 0,
        symbols: None,
    },
    usage: [
        HipUsage {
            vgprs: 47,
            served: true,
            sgprs: 56,
            lds: 8584,
            private: 0,
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 47,
            served: true,
            sgprs: 56,
            lds: 8584,
            private: 0,
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 47,
            served: true,
            sgprs: 56,
            lds: 8584,
            private: 0,
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 47,
            served: true,
            sgprs: 56,
            lds: 8584,
            private: 0,
            bound: 1024,
            wave: 32,
        },
    ],
}];
