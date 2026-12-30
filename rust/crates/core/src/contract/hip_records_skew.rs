//! Gate 5's records of the prompt's skewed-row matrix-core tile (affine_wmma_skew), 4-bit.
//!
//! Port of `zig/src/core/contract/hip_records_skew.zig` (23 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_skew.zig:13  pub const records`.
pub const RECORDS: [Record; 1] = [Record {
    launch: HipLaunch {
        name: "wmma skew tile 4-bit",
        symbol: "_ZN2tf4rocm16affine_wmma_skewILi4EEEvNS0_6AffineE",
        image: "affine_tiles",
        threads: 256,
        dynamic: 0,
        symbols: None,
    },
    usage: [
        HipUsage {
            vgprs: 0,
            served: false,
            sgprs: 0,
            lds: 0,
            private: 0,
            bound: 1024,
            wave: 32,
        },
        HipUsage {
            vgprs: 217,
            served: true,
            sgprs: 58,
            lds: 39936,
            private: 0,
            bound: 256,
            wave: 32,
        },
        HipUsage {
            vgprs: 217,
            served: true,
            sgprs: 58,
            lds: 39936,
            private: 0,
            bound: 256,
            wave: 32,
        },
        HipUsage {
            vgprs: 0,
            served: false,
            sgprs: 0,
            lds: 0,
            private: 0,
            bound: 1024,
            wave: 32,
        },
    ],
}];
