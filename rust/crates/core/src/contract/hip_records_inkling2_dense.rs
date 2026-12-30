//! Inkling 2's HIP dense projections (the inkling2_dense image), from the code objects for all four chips.
//!
//! Port of `zig/src/core/contract/hip_records_inkling2_dense.zig` (25 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_inkling2_dense.zig:11  pub const records`.
pub const RECORDS: [Record; 8] = [
    Record {
        launch: HipLaunch {
            name: "inkling2_dense tf_ink2_dense",
            symbol: "tf_ink2_dense",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2_dense tf_ink2_dense_ctl_w32",
            symbol: "tf_ink2_dense_ctl_w32",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 50,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 58,
                served: true,
                sgprs: 50,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 58,
                served: true,
                sgprs: 50,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 58,
                served: true,
                sgprs: 52,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2_dense tf_ink2_dense_ctl_serial",
            symbol: "tf_ink2_dense_ctl_serial",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 26,
                served: true,
                sgprs: 24,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 25,
                served: true,
                sgprs: 26,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 25,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 25,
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
            name: "inkling2_dense tf_ink2_dense_ctl_quarters",
            symbol: "tf_ink2_dense_ctl_quarters",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2_dense tf_ink2_dense_ctl_seq_join",
            symbol: "tf_ink2_dense_ctl_seq_join",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 124,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 120,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 120,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 120,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2_dense tf_ink2_dense_ctl_unfused",
            symbol: "tf_ink2_dense_ctl_unfused",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 117,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 117,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 117,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 117,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2_dense tf_ink2_dense_ctl_row_late",
            symbol: "tf_ink2_dense_ctl_row_late",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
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
            name: "inkling2_dense tf_ink2_dense_ctl_neighbour",
            symbol: "tf_ink2_dense_ctl_neighbour",
            image: "inkling2_dense",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 123,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 119,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `hip_records_inkling2_dense.zig:22  test "Inkling 2 HIP dense launch records cover HIP-DOT-Q4's kernel and its controls on all served chips"`.
    #[test]
    fn inkling_2_hip_dense_launch_records_cover_hip_dot_q4_s_kernel_and_its_controls_on_all_served_chips()
     {
        assert_eq!(RECORDS.len(), 8);
        assert_eq!(super::super::hip_records::check(&RECORDS, false), 0);
    }
}
