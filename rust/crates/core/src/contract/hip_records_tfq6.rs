//! Gate 5 for the TFQ v6 wave32 A16 and A8 MoE kernels (quant/tfq6_moe.hip) across all four RDNA chips.
//!
//! Port of `zig/src/core/contract/hip_records_tfq6.zig` (42 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_tfq6.zig:5  pub const records`.
pub const RECORDS: [Record; 4] = [
    Record {
        launch: HipLaunch {
            name: "tfq6 moe tf_tfq6_moe_gu_a16",
            symbol: "tf_tfq6_moe_gu_a16",
            image: "tfq6",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 179,
                served: true,
                sgprs: 88,
                lds: 12432,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 174,
                served: true,
                sgprs: 88,
                lds: 12432,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 170,
                served: true,
                sgprs: 89,
                lds: 12432,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 170,
                served: true,
                sgprs: 92,
                lds: 12432,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "tfq6 moe tf_tfq6_moe_down_a16",
            symbol: "tf_tfq6_moe_down_a16",
            image: "tfq6",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 131,
                served: true,
                sgprs: 62,
                lds: 4208,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 133,
                served: true,
                sgprs: 62,
                lds: 4208,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 133,
                served: true,
                sgprs: 62,
                lds: 4208,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 130,
                served: true,
                sgprs: 65,
                lds: 4208,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "tfq6 moe tf_tfq6_moe_gu_a8",
            symbol: "tf_tfq6_moe_gu_a8",
            image: "tfq6",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 180,
                served: true,
                sgprs: 90,
                lds: 9392,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 167,
                served: true,
                sgprs: 90,
                lds: 9392,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 166,
                served: true,
                sgprs: 91,
                lds: 9392,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 164,
                served: true,
                sgprs: 94,
                lds: 9392,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "tfq6 moe tf_tfq6_moe_down_a8",
            symbol: "tf_tfq6_moe_down_a8",
            image: "tfq6",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 137,
                served: true,
                sgprs: 64,
                lds: 5264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 133,
                served: true,
                sgprs: 64,
                lds: 5264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 133,
                served: true,
                sgprs: 64,
                lds: 5264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 130,
                served: true,
                sgprs: 67,
                lds: 5264,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];
