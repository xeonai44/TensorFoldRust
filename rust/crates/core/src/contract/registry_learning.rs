//! Living Weights' CUDA records: the training launches measured on nvcc
//! 13.0, and where 13.2 compiles them otherwise.
//!
//! Port of `zig/src/core/contract/registry_learning.zig` (65 lines) and the
//! two pending-record files it re-exports. The tables are functions because
//! Rust's `Default` is not const, and they were copied by generator from the
//! Zig sources.

use super::limits::{SMS, Usage};
use super::registry_shared_attention::{CudaRecord, Override};
use crate::contract::limits::CudaLaunch;

/// The training launches still owed receipts.
///
/// Upstream: `gradient_pending.zig:2  pub const records` (re-exported at
/// `registry_learning.zig:5`).
pub fn gradient_pending() -> [CudaRecord; 96] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_front threads 128",
                symbol: "tf_gdn_front",
                image: "gdn_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_scan_fwd threads 256",
                symbol: "tf_gdn_scan_fwd",
                image: "gdn_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 48,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_norm_back threads 128",
                symbol: "tf_gdn_norm_back",
                image: "gdn_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [Usage {
                regs: 0,
                static_: 0,
                ..Usage::default()
            }; SMS.len()],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "control: frozen sigmoid GDN backward",
                symbol: "tf_ctl_gdn_norm_back_sigmoid",
                image: "gdn_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [Usage {
                regs: 0,
                static_: 0,
                ..Usage::default()
            }; SMS.len()],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_scan_back threads 256",
                symbol: "tf_gdn_scan_back",
                image: "gdn_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 99,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 99,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 99,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 100,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 100,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_qk_back threads 128",
                symbol: "tf_gdn_qk_back",
                image: "gdn_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_conv_back threads 256",
                symbol: "tf_gdn_conv_back",
                image: "gdn_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_dequant threads 256",
                symbol: "tf_gdn_dequant",
                image: "gdn_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 32",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 64",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 96",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 96,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 128",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 160",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 160,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 192",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 192,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 224",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 224,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 256",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 288",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 288,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 320",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 320,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 352",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 352,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 384",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 384,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 416",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 416,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 448",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 448,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 480",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 480,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 512",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 512,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 544",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 544,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 576",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 576,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 608",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 608,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 640",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 640,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 672",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 672,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 704",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 704,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 736",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 736,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 768",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 768,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 800",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 800,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 832",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 832,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 864",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 864,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 896",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 896,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 928",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 928,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 960",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 960,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 992",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 992,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "gdn_train tf_gdn_gates_back threads 1024",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_back threads 128",
                symbol: "tf_q4_back",
                image: "train_q4",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 54,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_back_bf threads 128",
                symbol: "tf_q4_back_bf",
                image: "train_q4",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 54,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_sum_parts threads 256",
                symbol: "tf_q4_sum_parts",
                image: "train_q4",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_experts_mm threads 64",
                symbol: "tf_q4_experts_mm",
                image: "train_q4",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 90,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 90,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_experts_nt threads 64",
                symbol: "tf_q4_experts_nt",
                image: "train_q4",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_swiglu_back threads 128",
                symbol: "tf_q4_swiglu_back",
                image: "train_q4",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 44,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 44,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_experts_nt_packed threads 64",
                symbol: "tf_q4_experts_nt_packed",
                image: "train_q4",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 83,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 83,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 68,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 68,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_experts_mm_packed threads 64",
                symbol: "tf_q4_experts_mm_packed",
                image: "train_q4",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 81,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 81,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_route_back threads 256",
                symbol: "tf_q4_route_back",
                image: "train_q4",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 136,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 136,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 136,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 136,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 136,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_q4 tf_q4_axpy threads 256",
                symbol: "tf_q4_axpy",
                image: "train_q4",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_q threads 256",
                symbol: "tf_gattn_q",
                image: "train_attn",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_gate_back threads 256",
                symbol: "tf_gattn_gate_back",
                image: "train_attn",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 32",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 32",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 32",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 32,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 64",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 64",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 64",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 64,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 96",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 96,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 96",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 96,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 96",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 96,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 128",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 128",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 128",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 160",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 160,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 160",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 160,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 160",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 160,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 192",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 192,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 192",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 192,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 192",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 192,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 224",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 224,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 224",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 224,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 224",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 224,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep threads 256",
                symbol: "tf_gattn_prep",
                image: "train_attn",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train_attn tf_gattn_prep_back threads 256",
                symbol: "tf_gattn_prep_back",
                image: "train_attn",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_attn_kv threads 256",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_softmax threads 1024",
                symbol: "tf_train_softmax",
                image: "train",
                threads: 1024,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_logits threads 256",
                symbol: "tf_train_logits",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_sort_pairs threads 256",
                symbol: "tf_train_sort_pairs",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_experts_tiles threads 1",
                symbol: "tf_train_experts_tiles",
                image: "train",
                threads: 1,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_pairs_out threads 256",
                symbol: "tf_train_pairs_out",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_zero threads 256",
                symbol: "tf_train_zero",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_narrow threads 256",
                symbol: "tf_train_narrow",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "train tf_train_gemm threads 128",
                symbol: "tf_train_gemm",
                image: "train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_hc_branch_back threads 256",
                symbol: "tf_fn_hc_branch_back",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_hc_mix_back threads 256",
                symbol: "tf_fn_hc_mix_back",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_hc_act_back threads 256",
                symbol: "tf_fn_hc_act_back",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_hc_norm_back threads 256",
                symbol: "tf_fn_hc_norm_back",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_pocket_in threads 128",
                symbol: "tf_fn_pocket_in",
                image: "flashnext_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_pocket_in_rows threads 256",
                symbol: "tf_fn_pocket_in_rows",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_pocket_out threads 128",
                symbol: "tf_fn_pocket_out",
                image: "flashnext_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 48,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_pocket_out_rows threads 128",
                symbol: "tf_fn_pocket_out_rows",
                image: "flashnext_train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_pocket_back threads 256",
                symbol: "tf_fn_pocket_back",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 42,
                    static_: 1536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1536,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_train tf_fn_pocket_grad threads 256",
                symbol: "tf_fn_pocket_grad",
                image: "flashnext_train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_batch fn_moe_sum threads 256",
                symbol: "fn_moe_sum",
                image: "flashnext_batch",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "flashnext_hc fn_hc_upmix_up threads 256",
                symbol: "fn_hc_upmix_up",
                image: "flashnext_hc",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 69,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 78,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 78,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// Qwen's learning launches still owed receipts.
///
/// Upstream: `qwen_learning_pending.zig:2  pub const records` (re-exported at
/// `registry_learning.zig:6`).
pub fn qwen_learning_pending() -> [CudaRecord; 34] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_train_zero",
                symbol: "tf_train_zero",
                image: "train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_gemm_q4w_bf",
                symbol: "tf_q27_gemm_q4w_bf",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_gemm_q4w",
                symbol: "tf_q27_gemm_q4w",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_gemm_q4_bf",
                symbol: "tf_q27_gemm_q4_bf",
                image: "qwen27_train",
                threads: 128,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_gemm_q4",
                symbol: "tf_q27_gemm_q4",
                image: "qwen27_train",
                threads: 128,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_sum_parts",
                symbol: "tf_sum_parts",
                image: "attn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_fit_step",
                symbol: "tf_q27_fit_step",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 40,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_zero_rows",
                symbol: "tf_q27_zero_rows",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_train_softmax",
                symbol: "tf_train_softmax",
                image: "train",
                threads: 1024,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_train_rms_back",
                symbol: "tf_train_rms_back",
                image: "train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_axpy",
                symbol: "tf_axpy",
                image: "attn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_add_bf16",
                symbol: "tf_q27_add_bf16",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 8,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_cols",
                symbol: "tf_q27_cols",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_pocket_rows",
                symbol: "tf_q27_pocket_rows",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 34,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 512,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_pocket_back",
                symbol: "tf_q27_pocket_back",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 44,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_pocket_grad",
                symbol: "tf_q27_pocket_grad",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_swiglu_back",
                symbol: "tf_q27_swiglu_back",
                image: "qwen27_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_attn_prep",
                symbol: "tf_attn_prep",
                image: "attn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_attn_gate_back",
                symbol: "tf_attn_gate_back",
                image: "attn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_attn_q",
                symbol: "tf_attn_q",
                image: "attn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 47,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 18560,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_train_attn_kv",
                symbol: "tf_train_attn_kv",
                image: "train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_attn_prep_back",
                symbol: "tf_attn_prep_back",
                image: "attn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_fit_dots",
                symbol: "tf_q27_fit_dots",
                image: "qwen27_train",
                threads: 256,
                dynamic: 20480,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 31,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_q27_fit_dots_tree",
                symbol: "tf_q27_fit_dots_tree",
                image: "qwen27_train",
                threads: 256,
                dynamic: 20480,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_front",
                symbol: "tf_gdn_front",
                image: "gdn_train",
                threads: 128,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 1024,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_scan_fwd",
                symbol: "tf_gdn_scan_fwd",
                image: "gdn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 48,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_norm_back",
                symbol: "tf_gdn_norm_back",
                image: "gdn_train",
                threads: 128,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [Usage {
                regs: 0,
                static_: 0,
                ..Usage::default()
            }; SMS.len()],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_scan_back",
                symbol: "tf_gdn_scan_back",
                image: "gdn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 99,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 99,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 99,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 100,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 100,
                    static_: 9536,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_qk_back",
                symbol: "tf_gdn_qk_back",
                image: "gdn_train",
                threads: 128,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_gates_back",
                symbol: "tf_gdn_gates_back",
                image: "gdn_train",
                threads: 64,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_conv_back",
                symbol: "tf_gdn_conv_back",
                image: "gdn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_gdn_dequant",
                symbol: "tf_gdn_dequant",
                image: "gdn_train",
                threads: 256,
                dynamic: 0,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_train_narrow",
                symbol: "tf_train_narrow",
                image: "train",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 10,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "27B tf_train_gemm",
                symbol: "tf_train_gemm",
                image: "train",
                threads: 128,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// The learning, paging and changed attention launches nvcc 13.2 compiles
/// differently, from every SM's image.
///
/// Upstream: `registry_learning.zig:8  pub const cuda_132`.
pub fn cuda_132() -> [Override; 34] {
    [
        Override {
            name: "gdn_train tf_gdn_qk_back threads 128",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "gdn_train tf_gdn_conv_back threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_q4 tf_q4_experts_nt threads 64",
            usage: [
                Usage {
                    regs: 72,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 78,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 78,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_q4 tf_q4_swiglu_back threads 128",
            usage: [
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_q4 tf_q4_experts_nt_packed threads 64",
            usage: [
                Usage {
                    regs: 72,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 83,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 83,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 74,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 74,
                    static_: 10816,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_q4 tf_q4_experts_mm_packed threads 64",
            usage: [
                Usage {
                    regs: 72,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 81,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 81,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 10304,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 32",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 64",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 96",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 128",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 160",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 192",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 224",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train_attn tf_gattn_prep_back threads 256",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train tf_train_softmax threads 1024",
            usage: [
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 41,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 41,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train tf_train_logits threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train tf_train_sort_pairs threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 4096,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "train tf_train_pairs_out threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_train tf_fn_hc_mix_back threads 256",
            usage: [
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_train tf_fn_hc_act_back threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_train tf_fn_hc_norm_back threads 256",
            usage: [
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_train tf_fn_pocket_out threads 128",
            usage: [
                Usage {
                    regs: 48,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_train tf_fn_pocket_out_rows threads 128",
            usage: [
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 2048,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_train tf_fn_pocket_grad threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_batch fn_moe_sum threads 256",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "flashnext_hc fn_hc_upmix_up threads 256",
            usage: [
                Usage {
                    regs: 69,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 2048,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_q27_gemm_q4w",
            usage: [
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 37888,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_q27_zero_rows",
            usage: [
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 13,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_train_softmax",
            usage: [
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 41,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 41,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_train_rms_back",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_q27_pocket_grad",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_attn_prep_back",
            usage: [
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 1152,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_gdn_qk_back",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "27B tf_gdn_conv_back",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::registry_shared_attention::NONE;

    /// Upstream's two walks run `registry.checkCuda` and `registry.usageFor`
    /// (unported); this one pins the tables' size and their changed GDN
    /// entries.
    #[test]
    fn the_learning_tables_are_whole() {
        let gradient = gradient_pending();
        assert_eq!(gradient.len(), 96);
        assert!(gradient.iter().all(|r| r.launch.threads > 0));
        let qwen = qwen_learning_pending();
        assert_eq!(qwen.len(), 34);
        assert!(qwen.iter().all(|r| r.launch.threads > 0));
        let all: Vec<&CudaRecord> = gradient.iter().chain(&qwen).collect();
        assert!(all.iter().any(|r| r.launch.symbol == "tf_gdn_norm_back"));
        assert!(
            all.iter()
                .any(|r| r.launch.symbol == "tf_ctl_gdn_norm_back_sigmoid")
        );
        assert!(all.iter().any(|r| r.usage == NONE));
        let over = cuda_132();
        assert_eq!(over.len(), 34);
        assert!(over.iter().all(|o| !o.name.is_empty()));
        let mut names: Vec<&str> = over.iter().map(|o| o.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), over.len());
    }
}
