//! Gate 5's record of the unquantized embedding gather (elementwise.hpp's tf_embed_dense, fp32 or bf16 tables).
//!
//! Port of `zig/src/core/contract/hip_records_embed.zig` (13 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_embed.zig:5  pub const records`.
pub const RECORDS: [Record; 1] = [Record {
    launch: HipLaunch {
        name: "embedding gather tf_embed_dense",
        symbol: "tf_embed_dense",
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
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 13,
            served: true,
            sgprs: 21,
            lds: 0,
            private: 0,
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 13,
            served: true,
            sgprs: 21,
            lds: 0,
            private: 0,
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 13,
            served: true,
            sgprs: 23,
            lds: 0,
            private: 0,
            bound: 1024,
            wave: 32,
        },
    ],
}];
