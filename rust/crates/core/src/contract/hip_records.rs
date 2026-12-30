//! The HIP launches gate 5 checks: each one's threads and LDS, and what hipcc made of it on every RDNA chip we serve.
//!
//! Port of `zig/src/core/contract/hip_records.zig` (600 lines).
//! Comptime string-building helpers (`tile`, `relu2Tile`, ...) are expanded into
//! static literals here; every record, symbol and usage row matches upstream.

use super::limits::{self, HipLaunch, HipUsage};

/// A HIP launch and what hipcc made of it for gfx1030, gfx1100, gfx1151 and
/// gfx1201 (limits.rdna's order).
///
/// Upstream: `hip_records.zig:8  pub const Record`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub launch: HipLaunch,
    pub usage: [HipUsage; 4],
}

/// Upstream: `hip_records.zig:25  pub const own_count`.
pub const OWN_COUNT: usize = 41;

/// Upstream: `hip_records.zig:27  const own_records` (the 41 records declared here).
pub const OWN_RECORDS: [Record; 41] = [
    Record {
        launch: HipLaunch {
            name: "RMS norm tf_rms_rows",
            symbol: "tf_rms_rows",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 58,
                served: true,
                sgprs: 45,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 43,
                served: true,
                sgprs: 45,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 45,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 45,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "RMS norm rms_kernel<__half>",
            symbol: "_ZN2tf4rocm10rms_kernelI6__halfEEvPKT_PKfPS3_if",
            image: "act",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 11,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 11,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "RMS norm rms_kernel<hip_bfloat16>",
            symbol: "_ZN2tf4rocm10rms_kernelI12hip_bfloat16EEvPKT_PKfPS3_if",
            image: "act",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 11,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 11,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 18,
                lds: 32772,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "mamba tf_mamba_conv",
            symbol: "tf_mamba_conv",
            image: "mamba",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 26,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 26,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 26,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "mamba tf_mamba_dt",
            symbol: "tf_mamba_dt",
            image: "mamba",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 16,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 16,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 16,
                served: true,
                sgprs: 25,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 16,
                served: true,
                sgprs: 27,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "mamba tf_mamba_scan",
            symbol: "tf_mamba_scan",
            image: "mamba",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 127,
                served: true,
                sgprs: 42,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 126,
                served: true,
                sgprs: 42,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 125,
                served: true,
                sgprs: 43,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 121,
                served: true,
                sgprs: 43,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "mamba tf_mamba_gnorm",
            symbol: "tf_mamba_gnorm",
            image: "mamba",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 23,
                served: true,
                sgprs: 24,
                lds: 16,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 23,
                served: true,
                sgprs: 24,
                lds: 16,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 23,
                served: true,
                sgprs: 24,
                lds: 16,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 23,
                served: true,
                sgprs: 24,
                lds: 16,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "nemotron tf_nemo_select",
            symbol: "tf_nemo_select",
            image: "ops",
            threads: 32,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 26,
                lds: 8320,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 26,
                lds: 8320,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 26,
                lds: 8320,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 26,
                lds: 8320,
                private: 0,
                bound: 32,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "nemotron tf_nemo_select_rank",
            symbol: "tf_nemo_select_rank",
            image: "ops",
            threads: 512,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 30,
                lds: 8320,
                private: 0,
                bound: 512,
                wave: 32,
            },
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 30,
                lds: 8320,
                private: 0,
                bound: 512,
                wave: 32,
            },
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 30,
                lds: 8320,
                private: 0,
                bound: 512,
                wave: 32,
            },
            HipUsage {
                vgprs: 27,
                served: true,
                sgprs: 29,
                lds: 8320,
                private: 0,
                bound: 512,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "nemotron tf_nemo_relu2",
            symbol: "tf_nemo_relu2",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 9,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 10,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 10,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "nemotron tf_nemo_localize",
            symbol: "tf_nemo_localize",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 10,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 10,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 9,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "nemotron tf_nemo_combine",
            symbol: "tf_nemo_combine",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 9,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 9,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 9,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_score_f16",
            symbol: "tf_plan_score_f16",
            image: "plan",
            threads: 128,
            dynamic: 8192,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 33,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_score_bf16",
            symbol: "tf_plan_score_bf16",
            image: "plan",
            threads: 128,
            dynamic: 8192,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 33,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_softmax_stats",
            symbol: "tf_softmax_stats",
            image: "attention",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 61,
                served: true,
                sgprs: 32,
                lds: 1024,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 70,
                served: true,
                sgprs: 32,
                lds: 1024,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 70,
                served: true,
                sgprs: 32,
                lds: 1024,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 70,
                served: true,
                sgprs: 32,
                lds: 1024,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_apply_f16",
            symbol: "tf_plan_apply_f16",
            image: "plan",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_apply_bf16",
            symbol: "tf_plan_apply_bf16",
            image: "plan",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 44,
                lds: 8192,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_sum_partials",
            symbol: "tf_sum_partials",
            image: "attention",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 21,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 21,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 21,
                served: true,
                sgprs: 20,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 21,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "moe shared gate tf_moe_combine_gate",
            symbol: "tf_moe_combine_gate",
            image: "act",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 9,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 9,
                served: true,
                sgprs: 30,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 9,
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
            name: "add rms tf_add_rms_f16",
            symbol: "tf_add_rms_f16",
            image: "act",
            threads: 1024,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 50,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "add rms tf_add_rms_bf16",
            symbol: "tf_add_rms_bf16",
            image: "act",
            threads: 1024,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 51,
                served: true,
                sgprs: 40,
                lds: 32772,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "mamba tf_mamba_conv_window",
            symbol: "tf_mamba_conv_window",
            image: "mamba",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 32,
                served: true,
                sgprs: 44,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 32,
                served: true,
                sgprs: 44,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 31,
                served: true,
                sgprs: 44,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 31,
                served: true,
                sgprs: 45,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "mamba tf_mamba_scan_snap",
            symbol: "tf_mamba_scan_snap",
            image: "mamba",
            threads: 128,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 137,
                served: true,
                sgprs: 51,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 136,
                served: true,
                sgprs: 51,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 135,
                served: true,
                sgprs: 52,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 131,
                served: true,
                sgprs: 52,
                lds: 20544,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 1x2",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi1ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 93,
                served: true,
                sgprs: 53,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 112,
                served: true,
                sgprs: 54,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 112,
                served: true,
                sgprs: 54,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 112,
                served: true,
                sgprs: 56,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 1x4",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi1ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 178,
                served: true,
                sgprs: 56,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 200,
                served: true,
                sgprs: 57,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 200,
                served: true,
                sgprs: 57,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 200,
                served: true,
                sgprs: 59,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 1x8",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi1ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi1ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 231,
                served: true,
                sgprs: 59,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 237,
                served: true,
                sgprs: 60,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 237,
                served: true,
                sgprs: 60,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 237,
                served: true,
                sgprs: 62,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 2x2",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi2ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 89,
                served: true,
                sgprs: 60,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 94,
                served: true,
                sgprs: 61,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 94,
                served: true,
                sgprs: 61,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 94,
                served: true,
                sgprs: 63,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 2x4",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi2ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 160,
                served: true,
                sgprs: 62,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 137,
                served: true,
                sgprs: 63,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 137,
                served: true,
                sgprs: 63,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 137,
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
            name: "relu2 stream tile 4-bit 2x8",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi2ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi2ELi8EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 156,
                served: true,
                sgprs: 66,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 239,
                served: true,
                sgprs: 67,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 239,
                served: true,
                sgprs: 67,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 239,
                served: true,
                sgprs: 69,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 4x2",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi4ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi2EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 125,
                served: true,
                sgprs: 68,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 124,
                served: true,
                sgprs: 69,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 124,
                served: true,
                sgprs: 69,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 124,
                served: true,
                sgprs: 71,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "relu2 stream tile 4-bit 4x4",
            symbol: "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
            image: "affine_tiles",
            threads: 128,
            dynamic: 0,
            symbols: Some([
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_6DotF16ELi4ELi4ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
                "_ZN2tf4rocm24affine_dot2_stream_relu2INS0_7DotBF16ELi4ELi4ELi4EEEvNS0_6AffineENS0_11StreamSidesEii",
            ]),
        },
        usage: [
            HipUsage {
                vgprs: 176,
                served: true,
                sgprs: 70,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 182,
                served: true,
                sgprs: 71,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 182,
                served: true,
                sgprs: 71,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 182,
                served: true,
                sgprs: 73,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_kv_write_act",
            symbol: "tf_plan_kv_write_act",
            image: "plan",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 26,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 26,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 26,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 20,
                served: true,
                sgprs: 28,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_score_act_f16",
            symbol: "tf_plan_score_act_f16",
            image: "plan",
            threads: 128,
            dynamic: 8192,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 29,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_score_act_bf16",
            symbol: "tf_plan_score_act_bf16",
            image: "plan",
            threads: 128,
            dynamic: 8192,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 34,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 32,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
            HipUsage {
                vgprs: 48,
                served: true,
                sgprs: 29,
                lds: 0,
                private: 0,
                bound: 128,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "Flash Next wide norm tf_fn_rms_wide_waves",
            symbol: "tf_fn_rms_wide_waves",
            image: "flashnext",
            threads: 32,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 12,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 42,
                served: true,
                sgprs: 12,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
            HipUsage {
                vgprs: 41,
                served: true,
                sgprs: 12,
                lds: 0,
                private: 0,
                bound: 32,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "Flash Next wide norm tf_fn_rms_wide_apply",
            symbol: "tf_fn_rms_wide_apply",
            image: "flashnext",
            threads: 64,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 64,
                wave: 32,
            },
            HipUsage {
                vgprs: 16,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 64,
                wave: 32,
            },
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 16,
                lds: 0,
                private: 0,
                bound: 64,
                wave: 32,
            },
            HipUsage {
                vgprs: 15,
                served: true,
                sgprs: 15,
                lds: 0,
                private: 0,
                bound: 64,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_sum_partials_act",
            symbol: "tf_sum_partials_act",
            image: "plan",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 22,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 22,
                served: true,
                sgprs: 24,
                lds: 0,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "argmax tf_argmax_part",
            symbol: "tf_argmax_part",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 17,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 18,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 17,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 8,
                served: true,
                sgprs: 16,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "argmax tf_argmax_join",
            symbol: "tf_argmax_join",
            image: "ops",
            threads: 256,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 21,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 21,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 21,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 10,
                served: true,
                sgprs: 20,
                lds: 2048,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_attend_f16",
            symbol: "tf_plan_attend_f16",
            image: "plan",
            threads: 1024,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 37,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 37,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 37,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 37,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "planned walk tf_plan_attend_bf16",
            symbol: "tf_plan_attend_bf16",
            image: "plan",
            threads: 1024,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 36,
                served: true,
                sgprs: 32,
                lds: 50688,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
];

/// Upstream: `hip_records.zig:504  pub const controls`.
pub const CONTROLS: [Record; 2] = [
    Record {
        launch: HipLaunch {
            name: "control: past its bounds",
            symbol: "tf_ctl_bounded",
            image: "contract_controls",
            threads: 512,
            dynamic: 0,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 10,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 18,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 10,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
            HipUsage {
                vgprs: 4,
                served: true,
                sgprs: 7,
                lds: 0,
                private: 0,
                bound: 256,
                wave: 32,
            },
        ],
    },
    Record {
        launch: HipLaunch {
            name: "control: 72 KiB of LDS",
            symbol: "tf_ctl_big_lds",
            image: "contract_controls",
            threads: 256,
            dynamic: 32768,
            symbols: None,
        },
        usage: [
            HipUsage {
                vgprs: 6,
                served: true,
                sgprs: 9,
                lds: 40960,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 6,
                served: true,
                sgprs: 8,
                lds: 40960,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 6,
                served: true,
                sgprs: 8,
                lds: 40960,
                private: 0,
                bound: 1024,
                wave: 32,
            },
            HipUsage {
                vgprs: 6,
                served: true,
                sgprs: 8,
                lds: 40960,
                private: 0,
                bound: 1024,
                wave: 32,
            },
        ],
    },
];

/// Every HIP record, in upstream's join order.
///
/// Upstream: `hip_records.zig:496  const own_records` tail plus `:499  pub const records`.
pub fn records() -> Vec<Record> {
    let mut out = OWN_RECORDS.to_vec();
    out.extend_from_slice(&super::hip_records_pair::RECORDS);
    out.extend_from_slice(&super::hip_records_prompt::RECORDS);
    out.extend_from_slice(&super::hip_records_draft::RECORDS);
    out.extend_from_slice(&super::hip_records_exl3::RECORDS);
    out.extend_from_slice(&super::hip_records_dsv41::RECORDS);
    out.extend_from_slice(&super::hip_records_score::RECORDS);
    out.extend_from_slice(&super::hip_records_score_rows::RECORDS);
    out.extend_from_slice(&super::hip_records_apply_rows::RECORDS);
    out.extend_from_slice(&super::hip_records_embed::RECORDS);
    out.extend_from_slice(&super::hip_records_tail::RECORDS);
    out.extend_from_slice(&super::hip_records_tap::RECORDS);
    out.extend_from_slice(&super::hip_records_sparse::RECORDS);
    out.extend_from_slice(&super::hip_records_stream::records());
    out.extend_from_slice(&super::hip_records_router::RECORDS);
    out.extend_from_slice(&super::hip_records_item::RECORDS);
    out.extend_from_slice(&super::hip_records_qwen3::RECORDS);
    out.extend_from_slice(&super::hip_records_columns::RECORDS);
    out.extend_from_slice(&super::hip_records_vision::RECORDS);
    out.extend_from_slice(&super::hip_records_dense_text::RECORDS);
    out.extend_from_slice(&super::hip_records_families::all());
    out.extend_from_slice(&super::hip_records_skew::RECORDS);
    out.extend_from_slice(&super::hip_records_gdn::RECORDS);
    out.extend_from_slice(&super::hip_records_nvfp4::RECORDS);
    out
}

/// Every HIP record's problems on every chip we serve, printed; returns how
/// many (a missing record is one).
///
/// Upstream: `hip_records.zig:537  pub fn check`.
pub fn check(list: &[Record], quiet: bool) -> usize {
    let mut out = String::new();
    let mut n: usize = 0;
    for r in list {
        for (t, u) in limits::RDNA.iter().zip(&r.usage) {
            if !u.served {
                if !quiet {
                    eprintln!("N/A  {} on {}: not served there", r.launch.name, t.name);
                }
            } else if u.vgprs == 0 {
                out.push_str(&format!(
                    "{} on {}: no compiled usage recorded\n",
                    r.launch.name, t.name
                ));
                n += 1;
            } else {
                n += limits::hip(&r.launch, u, t, &mut out);
            }
        }
    }
    if !quiet && !out.is_empty() {
        eprint!("{out}");
    }
    n
}

/// A planted control needs compiled usage and a real limit violation on every
/// chip; returns missed chips.
///
/// Upstream: `hip_records.zig:554  pub fn controlProblems`.
pub fn control_problems(r: &Record, quiet: bool) -> usize {
    let mut out = String::new();
    let mut n: usize = 0;
    for (chip, usage) in limits::RDNA.iter().zip(&r.usage) {
        if usage.vgprs == 0 {
            n += 1;
            out.push_str(&format!(
                "{} on {}: no compiled usage for control\n",
                r.launch.name, chip.name
            ));
        } else if limits::hip(&r.launch, usage, chip, &mut out) == 0 {
            n += 1;
            out.push_str(&format!(
                "{} on {}: planted control fits\n",
                r.launch.name, chip.name
            ));
        }
    }
    if !quiet && n != 0 {
        eprint!("{out}");
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `hip_records.zig:571  test "every registered HIP launch fits every RDNA chip we serve, and each planted control breaks one"`.
    #[test]
    fn every_registered_hip_launch_fits_every_rdna_chip_and_each_control_breaks_one() {
        assert_eq!(check(&records(), false), 0);
        for r in &CONTROLS {
            assert_eq!(control_problems(r, true), 0);
        }
        for r in &CONTROLS {
            let mut good = *r;
            for u in &mut good.usage {
                *u = HipUsage {
                    vgprs: 16,
                    ..HipUsage::default()
                };
            }
            good.launch.threads = 256;
            good.launch.dynamic = 0;
            assert_eq!(check(&[good], true), 0); // red only for what it plants
        }
    }

    /// Upstream: `hip_records.zig:584  test "a control cannot fit or lack compiled usage on any one chip"`.
    #[test]
    fn a_control_cannot_fit_or_lack_compiled_usage_on_any_one_chip() {
        for r in &CONTROLS {
            for i in 0..limits::RDNA.len() {
                let mut fits = *r;
                fits.usage[i] = HipUsage {
                    vgprs: 16,
                    bound: fits.launch.threads,
                    ..HipUsage::default()
                };
                assert_eq!(control_problems(&fits, true), 1);
                let mut missing = *r;
                missing.usage[i].vgprs = 0;
                assert_eq!(control_problems(&missing, true), 1);
                // a control is never excused as unserved
                let mut unserved = *r;
                unserved.usage[i] = HipUsage {
                    vgprs: 0,
                    served: false,
                    ..HipUsage::default()
                };
                assert_eq!(control_problems(&unserved, true), 1);
            }
        }
    }
}
