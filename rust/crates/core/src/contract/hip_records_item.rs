//! Gate 5's records of the routed prompt's few-row matrix-core tiles (affine_wmma_item), 4-bit.
//!
//! Port of `zig/src/core/contract/hip_records_item.zig` (26 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_item.zig:16  pub const records`.
pub const RECORDS: [Record; 1] = [Record {
    launch: HipLaunch {
        name: "wmma item tile 4-bit 64 rows",
        symbol: "_ZN2tf4rocm16affine_wmma_itemILi4ELi4EEEvNS0_6AffineE",
        image: "affine_tiles",
        threads: 256,
        dynamic: 0,
        symbols: None,
    },
    usage: [
        HipUsage {
            vgprs: 1,
            served: true,
            sgprs: 1,
            lds: 0,
            private: 0,
            bound: 256,
            wave: 32,
        },
        HipUsage {
            vgprs: 190,
            served: true,
            sgprs: 68,
            lds: 34304,
            private: 0,
            bound: 256,
            wave: 32,
        },
        HipUsage {
            vgprs: 190,
            served: true,
            sgprs: 68,
            lds: 34304,
            private: 0,
            bound: 256,
            wave: 32,
        },
        HipUsage {
            vgprs: 1,
            served: true,
            sgprs: 1,
            lds: 0,
            private: 0,
            bound: 256,
            wave: 32,
        },
    ],
}];
