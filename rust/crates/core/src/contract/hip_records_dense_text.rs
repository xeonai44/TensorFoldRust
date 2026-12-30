//! Measured resources of dense BF16 text operators, in limits.rdna order.
//!
//! Port of `zig/src/core/contract/hip_records_dense_text.zig` (23 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_dense_text.zig:4  pub const records`.
pub const RECORDS: [Record; 2] = [
    Record {
        launch: HipLaunch {
            name: "Dense BF16 embedding",
            symbol: "tf_embed_bf16",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 13,
                served: true,
                sgprs: 24,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "Torch BF16 RoPE",
            symbol: "tf_rope_torch_bf16",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 28,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];
