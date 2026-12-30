//! Inkling 2's HIP attention launches (the inkling2 image), re-derived from the code objects for all four chips.
//!
//! Port of `zig/src/core/contract/hip_records_inkling2.zig` (25 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_inkling2.zig:11  pub const records`.
pub const RECORDS: [Record; 8] = [
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_prep",
            symbol: "tf_ink2_prep",
            image: "inkling2",
            threads: 32,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 46,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 46,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 46,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 19,
                served: true,
                sgprs: 46,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_rel_table",
            symbol: "tf_ink2_rel_table",
            image: "inkling2",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 49,
                served: true,
                sgprs: 14,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 54,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 54,
                served: true,
                sgprs: 14,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 54,
                served: true,
                sgprs: 14,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_rel_table_e256",
            symbol: "tf_ink2_rel_table_e256",
            image: "inkling2",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 53,
                served: true,
                sgprs: 44,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 56,
                served: true,
                sgprs: 37,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 50,
                served: true,
                sgprs: 36,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 50,
                served: true,
                sgprs: 19,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_rel_table_e128",
            symbol: "tf_ink2_rel_table_e128",
            image: "inkling2",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 50,
                served: true,
                sgprs: 36,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 56,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 50,
                served: true,
                sgprs: 19,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 50,
                served: true,
                sgprs: 19,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_attn",
            symbol: "tf_ink2_attn",
            image: "inkling2",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 101,
                served: true,
                sgprs: 50,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 101,
                served: true,
                sgprs: 50,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 101,
                served: true,
                sgprs: 50,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 101,
                served: true,
                sgprs: 52,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_attn_fold",
            symbol: "tf_ink2_attn_fold",
            image: "inkling2",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 109,
                served: true,
                sgprs: 46,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 109,
                served: true,
                sgprs: 43,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 109,
                served: true,
                sgprs: 43,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 108,
                served: true,
                sgprs: 43,
                lds: 35072,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_attn_prompt",
            symbol: "tf_ink2_attn_prompt",
            image: "inkling2",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 88,
                served: true,
                sgprs: 43,
                lds: 37120,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 88,
                served: true,
                sgprs: 43,
                lds: 37120,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 88,
                served: true,
                sgprs: 43,
                lds: 37120,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 88,
                served: true,
                sgprs: 43,
                lds: 37120,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "inkling2 tf_ink2_merge",
            symbol: "tf_ink2_merge",
            image: "inkling2",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 18,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 18,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 18,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 38,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `hip_records_inkling2.zig:22  test "Inkling 2 HIP launch records cover prep, each extent's table, each attention path and the merge on all served chips"`.
    #[test]
    fn inkling_2_hip_launch_records_cover_prep_each_extent_s_table_each_attention_path_and_the_merge_on_all_served_chips()
     {
        assert_eq!(RECORDS.len(), 8);
        assert_eq!(super::super::hip_records::check(&RECORDS, false), 0);
    }
}
