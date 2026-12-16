//! The shared attention, sigmoid routing and dense-row CUDA launch records;
//! values retained from their fixtures.
//!
//! Port of `zig/src/core/contract/registry_shared_attention.zig` (58 lines).
//! The `Record` type it is generic over is [`CudaRecord`], whose `registry.zig`
//! home is not ported yet, so the record lives here with the table.

use super::limits::{CudaLaunch, SMS, Usage};

/// The symbol template of the one-warp shared attention kernels (`{}` is the
/// recorded head width).
///
/// Upstream: `registry_shared_attention.zig:3  const wattn_symbol`.
pub const WATTN_SYMBOL: &str =
    "_ZN16tf_window_prompt12wattn_kernelILi128ELi8ELi{}ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifii";

/// A CUDA launch and what nvcc made of it for the recorded SMs.
///
/// Upstream: `registry.zig:9  pub const CudaRecord`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaRecord {
    pub launch: CudaLaunch,
    pub usage: [Usage; SMS.len()],
    pub geometry_pending: bool,
    pub optional_shared: bool,
    /// Keep the independent later compiler selection when adding a late 13.0
    /// receipt.
    pub later_pending: bool,
}

impl CudaRecord {
    /// The all-unset record, usable in constants (upstream's struct-literal
    /// defaults are comptime values).
    pub const DEFAULT: CudaRecord = CudaRecord {
        launch: CudaLaunch::DEFAULT,
        usage: [Usage::DEFAULT; SMS.len()],
        geometry_pending: false,
        optional_shared: false,
        later_pending: false,
    };
}

impl Default for CudaRecord {
    fn default() -> CudaRecord {
        CudaRecord::DEFAULT
    }
}

/// No recorded usage: every SM zero.
///
/// Upstream: `registry.zig:20  pub const none`.
pub const NONE: [Usage; SMS.len()] = [Usage {
    regs: 0,
    static_: 0,
    bound: 0,
    local: 0,
}; SMS.len()];

/// A later nvcc's usage for one kernel.
///
/// Upstream: `registry.zig:213  pub const Override`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Override {
    pub name: &'static str,
    pub usage: [Usage; SMS.len()],
}

/// The shared attention, routing and dense-row records.
///
/// Upstream: `registry_shared_attention.zig:4  pub fn records`.
pub fn records() -> [CudaRecord; 42] {
    [
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_paths",
                symbol: "tf_tree_paths",
                image: "tree_attention",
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
                name: "tree attention tf_tree_shared",
                symbol: "tf_tree_shared",
                image: "tree_attention",
                threads: 128,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_w1",
                symbol: "tf_tree_shared_w1",
                image: "tree_attention",
                threads: 32,
                dynamic: 32768,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 195,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 195,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_w1s3",
                symbol: "tf_tree_shared_w1s3",
                image: "tree_attention",
                threads: 32,
                dynamic: 49152,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 190,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 190,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 190,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part",
                symbol: "tf_tree_part",
                image: "tree_attention",
                threads: 128,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_w1",
                symbol: "tf_tree_part_w1",
                image: "tree_attention",
                threads: 32,
                dynamic: 32768,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_w1s3",
                symbol: "tf_tree_part_w1s3",
                image: "tree_attention",
                threads: 32,
                dynamic: 49152,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_256",
                symbol: "tf_tree_shared_256",
                image: "tree_attention",
                threads: 128,
                dynamic: 73728,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_256_w1",
                symbol: "tf_tree_shared_256_w1",
                image: "tree_attention",
                threads: 32,
                dynamic: 40960,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 249,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 249,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_256_w1s3",
                symbol: "tf_tree_shared_256_w1s3",
                image: "tree_attention",
                threads: 32,
                dynamic: 57344,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 250,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 250,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_256",
                symbol: "tf_tree_part_256",
                image: "tree_attention",
                threads: 128,
                dynamic: 73728,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_256_w1",
                symbol: "tf_tree_part_256_w1",
                image: "tree_attention",
                threads: 32,
                dynamic: 40960,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 253,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 253,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_256_w1s3",
                symbol: "tf_tree_part_256_w1s3",
                image: "tree_attention",
                threads: 32,
                dynamic: 57344,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_merge",
                symbol: "tf_tree_merge",
                image: "tree_attention",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 114,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 114,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 114,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_pg",
                symbol: "tf_tree_shared_pg",
                image: "tree_attention",
                threads: 128,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 195,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 195,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 195,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_w1_pg",
                symbol: "tf_tree_shared_w1_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 32768,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_w1s3_pg",
                symbol: "tf_tree_shared_w1s3_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 49152,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 214,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_pg",
                symbol: "tf_tree_part_pg",
                image: "tree_attention",
                threads: 128,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 215,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 215,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_w1_pg",
                symbol: "tf_tree_part_w1_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 32768,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 196,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 189,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 189,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_w1s3_pg",
                symbol: "tf_tree_part_w1s3_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 49152,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 198,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 191,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 191,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_256_pg",
                symbol: "tf_tree_shared_256_pg",
                image: "tree_attention",
                threads: 128,
                dynamic: 73728,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_256_w1_pg",
                symbol: "tf_tree_shared_256_w1_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 40960,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 249,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 249,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_shared_256_w1s3_pg",
                symbol: "tf_tree_shared_256_w1s3_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 57344,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_256_pg",
                symbol: "tf_tree_part_256_pg",
                image: "tree_attention",
                threads: 128,
                dynamic: 73728,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_256_w1_pg",
                symbol: "tf_tree_part_256_w1_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 40960,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "tree attention tf_tree_part_256_w1s3_pg",
                symbol: "tf_tree_part_256_w1s3_pg",
                image: "tree_attention",
                threads: 32,
                dynamic: 57344,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "block attention tf_block_attention (up to 8 query heads a key head)",
                symbol: "tf_block_attention",
                image: "block_attention",
                threads: 256,
                dynamic: 16384,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 230,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention tf_window_part",
                symbol: "tf_window_part",
                image: "window_attention",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 55,
                    static_: 45824,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 50,
                    static_: 45824,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 50,
                    static_: 45824,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 45824,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 45824,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention tf_window_merge",
                symbol: "tf_window_merge",
                image: "window_attention",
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
                    regs: 48,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention tf_window_decode_tc",
                symbol: "tf_window_decode_tc",
                image: "window_attention",
                threads: 128,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 176,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 176,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 176,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 178,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 178,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention wattn_kernel<128, 8, 4, 8>",
                symbol: "_ZN16tf_window_prompt12wattn_kernelILi128ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifii",
                image: "window_attention",
                threads: 256,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention wattn_kernel<128, 8, 8, 8>",
                symbol: "_ZN16tf_window_prompt12wattn_kernelILi128ELi8ELi8ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifii",
                image: "window_attention",
                threads: 256,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention tf_window_prompt_h4_pg",
                symbol: "tf_window_prompt_h4_pg",
                image: "window_attention",
                threads: 256,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "window attention tf_window_prompt_h8_pg",
                symbol: "tf_window_prompt_h8_pg",
                image: "window_attention",
                threads: 256,
                dynamic: 65536,
                opt_in: true,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 223,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 229,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "moe tf_moe_topk_sigmoid",
                symbol: "tf_moe_topk_sigmoid",
                image: "moe_glue",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 32,
                    static_: 16704,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16704,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16704,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16704,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16704,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "moe tf_moe_topk_sigmoid_warp",
                symbol: "tf_moe_topk_sigmoid_warp",
                image: "moe_glue",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 63,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 63,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 63,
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
                name: "moe tf_moe_combine",
                symbol: "tf_moe_combine",
                image: "moe_glue",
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
                name: "dense rows tf_dense_rows_1",
                symbol: "tf_dense_rows_1",
                image: "dense_rows",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 30,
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
                    regs: 38,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "dense rows tf_dense_rows_4",
                symbol: "tf_dense_rows_4",
                image: "dense_rows",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 45,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 45,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "dense rows tf_dense_rows_16",
                symbol: "tf_dense_rows_16",
                image: "dense_rows",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 79,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 98,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 98,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "dense rows tf_dense_rows_32",
                symbol: "tf_dense_rows_32",
                image: "dense_rows",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 127,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 180,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 180,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
        CudaRecord {
            launch: CudaLaunch {
                name: "dense rows tf_dense_rows_tiled",
                symbol: "tf_dense_rows_tiled",
                image: "dense_rows",
                threads: 256,
                ..CudaLaunch::default()
            },
            usage: [
                Usage {
                    regs: 153,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 153,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 153,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 188,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 188,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
            ..CudaRecord::default()
        },
    ]
}

/// nvcc 13.2's registers for the head dim 128 one-warp shared _pg kernels,
/// which it allocates differently from 13.0.
///
/// Upstream: `registry_shared_attention.zig:51  pub fn nvcc132`.
pub fn nvcc132() -> [Override; 2] {
    [
        Override {
            name: "tree attention tf_tree_shared_w1_pg",
            usage: [
                Usage {
                    regs: 193,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 210,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 210,
                    static_: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tree attention tf_tree_shared_w1s3_pg",
            usage: [
                Usage {
                    regs: 193,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 193,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 213,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 213,
                    static_: 0,
                    ..Usage::default()
                },
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's registry-set walks live in `registry_sets_test.zig` (not
    /// ported); this one pins that the table is whole and the template is
    /// expanded at both recorded widths.
    #[test]
    fn the_shared_attention_records_are_whole() {
        assert_eq!(records().len(), 42);
        assert_eq!(records()[0].launch.symbol, "tf_tree_paths");
        assert_eq!(records()[0].launch.threads, 128);
        assert_eq!(records()[0].usage[0].regs, 32);
        assert!(
            records()
                .iter()
                .any(|r| r.launch.symbol == WATTN_SYMBOL.replace("{}", "4"))
        );
        assert!(
            records()
                .iter()
                .any(|r| r.launch.symbol == WATTN_SYMBOL.replace("{}", "8"))
        );
        assert!(records().iter().all(|r| r.launch.threads > 0));
        assert!(
            records()
                .iter()
                .any(|r| r.launch.dynamic == 65536 && r.launch.opt_in)
        );
        assert!(
            records()
                .iter()
                .all(|r| !r.geometry_pending && !r.optional_shared && !r.later_pending)
        );
        assert_eq!(nvcc132().len(), 2);
        assert!(nvcc132().iter().all(|o| o.name.contains("_pg")));
        let all = records();
        for o in nvcc132() {
            let base = all
                .iter()
                .find(|r| r.launch.name == o.name)
                .expect("a record");
            assert_ne!(o.usage, base.usage);
        }
    }
}
