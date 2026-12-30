//! Gate 5's records of Flash Next's indexer block scores and sparse attention on HIP.
//!
//! Port of `zig/src/core/contract/hip_records_sparse.zig` (50 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_sparse.zig:20  pub const records`.
pub const RECORDS: [Record; 5] = [
    Record {
        launch: HipLaunch {
            name: "flashnext tf_fn_idx_scores",
            symbol: "tf_fn_idx_scores",
            image: "flashnext",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 24,
                served: true,
                sgprs: 39,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 24,
                served: true,
                sgprs: 39,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 24,
                served: true,
                sgprs: 39,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 23,
                served: true,
                sgprs: 40,
                lds: 16384,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "flashnext tf_fn_sparse_lanes8_f16",
            symbol: "tf_fn_sparse_lanes8_f16",
            image: "flashnext",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 55,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 55,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 57,
                served: true,
                sgprs: 57,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 57,
                served: true,
                sgprs: 59,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "flashnext tf_fn_sparse_lanes8_bf16",
            symbol: "tf_fn_sparse_lanes8_bf16",
            image: "flashnext",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 55,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 55,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 57,
                served: true,
                sgprs: 57,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 57,
                served: true,
                sgprs: 59,
                lds: 26560,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "flashnext tf_fn_sparse_lanes12_f16",
            symbol: "tf_fn_sparse_lanes12_f16",
            image: "flashnext",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 73,
                served: true,
                sgprs: 57,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 73,
                served: true,
                sgprs: 57,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 71,
                served: true,
                sgprs: 59,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 71,
                served: true,
                sgprs: 61,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "flashnext tf_fn_sparse_lanes12_bf16",
            symbol: "tf_fn_sparse_lanes12_bf16",
            image: "flashnext",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 88,
                served: true,
                sgprs: 57,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 88,
                served: true,
                sgprs: 57,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 87,
                served: true,
                sgprs: 59,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 87,
                served: true,
                sgprs: 61,
                lds: 31264,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    /// Upstream: `hip_records_sparse.zig:41  test "tf_fn_idx_scores and tf_fn_sparse_lanes8 carry Gate 5 records fitting every served RDNA chip"`.
    #[test]
    fn tf_fn_idx_scores_and_tf_fn_sparse_lanes8_fit_every_served_rdna_chip() {
        for sym in [
            "tf_fn_idx_scores",
            "tf_fn_sparse_lanes8_f16",
            "tf_fn_sparse_lanes8_bf16",
        ] {
            let rec = super::super::hip_records::records()
                .into_iter()
                .rev()
                .find(|r| r.launch.symbol == sym)
                .expect("record");
            assert_eq!(super::super::hip_records::check(&[rec], true), 0);
        }
    }
}
