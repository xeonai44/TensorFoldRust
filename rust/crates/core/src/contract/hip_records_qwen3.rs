//! Gate 5 for qwen3's tf_heads_rows and BF16 dense GEMMs: dot2 serves all but gfx1030, the WMMA tile gfx1201 only.
//!
//! Port of `zig/src/core/contract/hip_records_qwen3.zig` (102 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::hip_records::Record;
use super::limits::{HipLaunch, HipUsage};

/// Upstream: `hip_records_qwen3.zig:9  pub const records`.
pub const RECORDS: [Record; 9] = [
    Record {
        launch: HipLaunch {
            name: "attention tf_heads_rows",
            symbol: "tf_heads_rows",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 17,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 17,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 17,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 17,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense gemm dense_gemm_block<DotBF16, 8>",
            symbol: "_ZN2tf4rocm16dense_gemm_blockINS0_7DotBF16ELi8EEEvNS0_6AffineE",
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
                vgprs: 254,
                served: true,
                sgprs: 34,
                lds: 42496,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 254,
                served: true,
                sgprs: 34,
                lds: 42496,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 254,
                served: true,
                sgprs: 34,
                lds: 42496,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense decode dense_decode_wave<DotBF16, 1>",
            symbol: "_ZN2tf4rocm17dense_decode_waveINS0_7DotBF16ELi1EEEvNS0_6AffineE",
            image: "affine_tiles",
            threads: 32,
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
                vgprs: 59,
                served: true,
                sgprs: 22,
                lds: 2176,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 22,
                lds: 2176,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 59,
                served: true,
                sgprs: 21,
                lds: 2176,
                private: 0,
                bound: 32,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense decode dense_decode_wave<DotBF16, 4>",
            symbol: "_ZN2tf4rocm17dense_decode_waveINS0_7DotBF16ELi4EEEvNS0_6AffineE",
            image: "affine_tiles",
            threads: 32,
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
                vgprs: 107,
                served: true,
                sgprs: 32,
                lds: 2176,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 107,
                served: true,
                sgprs: 32,
                lds: 2176,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 107,
                served: true,
                sgprs: 34,
                lds: 2176,
                private: 0,
                bound: 32,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense gemm dense_wmma12_gemm<DotBF16, W12Small>",
            symbol: "_ZN2tf4rocm17dense_wmma12_gemmINS0_7DotBF16ENS0_6W12GeoILi16ELi64ELi64ELi1ELi4EEEEEvNS0_6AffineE",
            image: "affine_tiles",
            threads: 128,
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
                vgprs: 0,
                served: false,
                sgprs: 0,
                lds: 0,
                private: 0,
                bound: 1024,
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
            HipUsage {
                vgprs: 80,
                served: true,
                sgprs: 24,
                lds: 23040,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense gemm dense_wmma12_gemm<DotBF16, W12Big>",
            symbol: "_ZN2tf4rocm17dense_wmma12_gemmINS0_7DotBF16ENS0_6W12GeoILi128ELi128ELi64ELi2ELi4EEEEEvNS0_6AffineE",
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
                vgprs: 0,
                served: false,
                sgprs: 0,
                lds: 0,
                private: 0,
                bound: 1024,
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
            HipUsage {
                vgprs: 202,
                served: true,
                sgprs: 24,
                lds: 65536,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense gemm dense_wmma12_gemm_silu<DotBF16, W12Pair>",
            symbol: "_ZN2tf4rocm22dense_wmma12_gemm_siluINS0_7DotBF16ENS0_6W12GeoILi16ELi64ELi64ELi1ELi2EEEEEvNS0_6AffineE",
            image: "affine_tiles",
            threads: 64,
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
                vgprs: 0,
                served: false,
                sgprs: 0,
                lds: 0,
                private: 0,
                bound: 1024,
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
            HipUsage {
                vgprs: 138,
                served: true,
                sgprs: 22,
                lds: 23040,
                private: 0,
                bound: 64,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense gemm dense_wmma12_gemm_silu<DotBF16, W12Big>",
            symbol: "_ZN2tf4rocm22dense_wmma12_gemm_siluINS0_7DotBF16ENS0_6W12GeoILi128ELi128ELi64ELi2ELi4EEEEEvNS0_6AffineE",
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
                vgprs: 0,
                served: false,
                sgprs: 0,
                lds: 0,
                private: 0,
                bound: 1024,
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
            HipUsage {
                vgprs: 202,
                served: true,
                sgprs: 22,
                lds: 65536,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "dense gemm tf_ref_wmma12_k32",
            symbol: "tf_ref_wmma12_k32",
            image: "contract_controls",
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
                vgprs: 0,
                served: false,
                sgprs: 0,
                lds: 0,
                private: 0,
                bound: 1024,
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
            HipUsage {
                vgprs: 144,
                served: true,
                sgprs: 24,
                lds: 40960,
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

    /// Upstream: `hip_records_qwen3.zig:94  test "a chip a record does not serve is skipped; a served chip without usage is still a problem"`.
    #[test]
    fn a_chip_a_record_does_not_serve_is_skipped_and_missing_usage_is_a_problem() {
        let launch = HipLaunch {
            name: "t",
            symbol: "t",
            image: "ops",
            threads: 256,
            ..HipLaunch::default()
        };
        let one = HipUsage {
            vgprs: 16,
            bound: 256,
            ..HipUsage::default()
        };
        let skip = Record {
            launch,
            usage: [
                HipUsage {
                    served: false,
                    ..HipUsage::default()
                },
                one,
                one,
                one,
            ],
        };
        assert_eq!(super::super::hip_records::check(&[skip], true), 0);
        let missing = Record {
            launch,
            usage: [HipUsage::default(), one, one, one],
        };
        assert_eq!(super::super::hip_records::check(&[missing], true), 1);
    }
}
