//! Gate 5's records of the router over the stored bf16 rows (decode.hip: tf_router_bf16) and the route (ops.hip).
//!
//! Port of `zig/src/core/contract/hip_records_router.zig` (43 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_router.zig:31  pub const records`.
pub const RECORDS: [Record; 3] = [
    Record {
        launch: HipLaunch {
            name: "router tf_router_bf16_f16",
            symbol: "tf_router_bf16_f16",
            image: "decode",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 35,
                served: true,
                sgprs: 64,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 35,
                served: true,
                sgprs: 64,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 35,
                served: true,
                sgprs: 64,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 35,
                served: true,
                sgprs: 65,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "router tf_router_bf16",
            symbol: "tf_router_bf16",
            image: "decode",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 64,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 64,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 64,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 65,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "moe route tf_moe_route",
            symbol: "tf_moe_route",
            image: "ops",
            threads: 256,
            dynamic: 47104,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 63,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 63,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 63,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 64,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
];
