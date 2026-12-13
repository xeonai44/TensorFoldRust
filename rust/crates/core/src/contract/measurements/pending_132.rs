//! Explicit pending-launch measurements; absent names and earlier
//! compilers stay pending.
//!
//! Port of `zig/src/core/contract/pending_132.zig` (18 lines) and the nine
//! measurement tables it reads. The tables are functions because Rust's
//! `Default` is not const.

use crate::contract::limits::{Nvcc, SMS, Usage};
use crate::contract::registry_extra::mhc_overrides;
use crate::contract::registry_shared_attention::Override;

/// The qwen_decode_132 receipts.
///
/// Upstream: `measurements/qwen_decode_132.zig:3  pub const records`.
fn qwen_decode_132() -> [Override; 6] {
    [
        Override {
            name: "tf_q35_argmax_merge",
            usage: [
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tf_q35_argmax_slices",
            usage: [
                Usage {
                    regs: 22,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tf_q35_norm",
            usage: [
                Usage {
                    regs: 57,
                    static_: 16416,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16416,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16416,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16416,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 16416,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tf_q35_sums",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 0,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tf_topk_merge",
            usage: [
                Usage {
                    regs: 24,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tf_topk_slices",
            usage: [
                Usage {
                    regs: 24,
                    static_: 16448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 16448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 16448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 16448,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 16448,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The deepseek_a_132 receipts.
///
/// Upstream: `measurements/deepseek_a_132.zig:3  pub const records`.
fn deepseek_a_132() -> [Override; 344] {
    [
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense315to_lanes_kernelEPKjPjxii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense316to_strips_kernelEPKjPjxii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi10ELi2ELi4ELi3EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi10ELi2ELi4ELi4EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi10ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi10ELi2ELi8ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi12ELi2ELi4ELi3EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi12ELi2ELi4ELi4EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi12ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 222,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi12ELi2ELi8ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi4ELi2ELi4ELi3EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi4ELi2ELi4ELi4EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi4ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi4ELi2ELi8ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi6ELi2ELi4ELi3EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi6ELi2ELi4ELi4EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi6ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi6ELi2ELi8ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi8ELi2ELi4ELi3EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi8ELi2ELi4ELi4EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi8ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 206,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_linear_kernelILi8ELi2ELi8ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_unpack_kernelILi10ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_unpack_kernelILi12ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_unpack_kernelILi4ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_unpack_kernelILi6ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_dense3 _ZN12dsv41_dense319lanes_unpack_kernelILi8ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts12group_kernelEPKiPiS2_S2_iiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 128,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts13rot_in_kernelI13__nv_bfloat16EEvPKT_iPKiPK6__halfS9_PS7_SA_iii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts13rot_in_kernelI6__halfEEvPKT_iPKiPKS1_S8_PS1_S9_iii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts14combine_kernelEPKfS1_Pfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts18combine_add_kernelEPKfS1_S1_P13__nv_bfloat16ii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts19down_combine_kernelI13__nv_bfloat16EEvPKfPKiPK6__halfPfS3_PT_iiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts19down_combine_kernelIfEEvPKfPKiPK6__halfPfS2_PT_iiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16384,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts20down_epilogue_kernelEPKfPKiPK6__halfPfiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN15tf_exl3_experts22gateup_epilogue_kernelEPKfPKiPK6__halfS6_S6_PS4_iiiifi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi10EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi11EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi12EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi13EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi14EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi15EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi16EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi2EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi3EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi4EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi5EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi6EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi7EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi8EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14dequant_kernelILi2ELi9EEEvPKjP6__halfii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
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
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi4ELi4ELi2ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 16448,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi4ELi4ELi2ELi2ELi16EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16448,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi4ELi4ELi2ELi8ELi8EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 89,
                    static_: 16448,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi1ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi1ELi2ELi16EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi1ELi8ELi8EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi2ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi2ELi2ELi16EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_exl3_experts _ZN8tf_exl3x14grouped_kernelILi2ELi8ELi4ELi2ELi8ELi8EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 134,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi10ELi2ELi4ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi10ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi12ELi2ELi4ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi12ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi4ELi2ELi4ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 246,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi4ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 239,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi6ELi2ELi4ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 244,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi6ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 245,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi8ELi2ELi4ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanes2_kernelILi8ELi2ELi8ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi10ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi10ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi10ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi12ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi12ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi12ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi14ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi14ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi2ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi2ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi2ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi3ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi3ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi3ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 226,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi4ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi4ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi4ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 194,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi5ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 232,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi5ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 232,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi5ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 232,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi6ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi6ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi6ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 230,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi7ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi7ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi7ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi8ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi8ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi8ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 212,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi10ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi10ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi10ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 220,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi12ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi12ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi12ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 218,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi14ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi14ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi14ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi16ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi16ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi16ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi2ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi2ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 115,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi2ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi3ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 161,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi3ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 161,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi3ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 153,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi4ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi4ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 117,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi4ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi5ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi5ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi5ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi6ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 165,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi6ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 165,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi6ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi7ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi7ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi7ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi8ELi2ELi2EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi8ELi2ELi4EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 154,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13linear_kernelILi8ELi2ELi8EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13rot_in_kernelEPKviPK6__halfPS2_i",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi10ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi12ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi14ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi16ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi2ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi3ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi4ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi5ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi6ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi7ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_linear _ZN14tf_exl3_linear13unpack_kernelILi8ELi2EEEvPKjP6__halfill",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_glue router_group_rot",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 6528,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi1ELi1ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi2ELi1ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi2ELi1ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li1EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li2EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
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
            name: "dsv41_x3gm _ZN10dsv41_x3gm10rot_kernelI6__halfLi1EEEvPKT_iPKiPKS1_S8_PS1_S9_iii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm10rot_kernelI6__halfLi2EEEvPKT_iPKiPKS1_S8_PS1_S9_iii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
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
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi10EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 21,
                    static_: 160,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi3EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 48,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi4EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 64,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi5EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 80,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi6EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 96,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi7EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 112,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm14dequant_kernelILi8EEEvPKjP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 128,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi10ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi10ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 152,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi10ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 119,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi10ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi10ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 149,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi3ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi3ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi3ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 124,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi3ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 243,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi3ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 161,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi4ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi4ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi4ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 124,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi4ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi4ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 159,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi5ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi5ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi5ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi5ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi5ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 143,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi6ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi6ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi6ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi6ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi6ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 143,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi7ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi7ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi7ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 123,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi7ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi7ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 149,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi8ELi1ELi16ELi2ELi6ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi8ELi1ELi16ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi8ELi1ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 125,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi8ELi2ELi16ELi4ELi3ELi16EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi8ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 149,
                    static_: 272,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi10ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi10ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi10ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi10ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi10ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi10ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 157,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi3ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi3ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi3ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi3ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi3ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi3ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi4ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi5ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi5ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi5ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi5ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi5ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi5ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi6ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi6ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi6ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi6ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi6ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi6ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi7ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi7ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi7ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi7ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi7ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi7ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi1ELi16ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi1ELi8ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi10ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi3ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi4ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 161,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi5ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 151,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 151,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi7ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi7ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi7ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 125,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi7ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 178,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi7ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 125,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi2ELi16ELi2ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 528,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 127,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi2ELi8ELi2ELi6ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm _ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi8ELi2ELi8ELi4ELi3ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 272,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 528,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi1ELi8ELi2ELi6ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi1ELi8ELi4ELi4ELi8ELi0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi1ELi8ELi4ELi4ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi2ELi8ELi4ELi4ELi8ELi0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 250,
                    static_: 544,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi2ELi8ELi4ELi4ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 544,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi2ELi1ELi1ELi8ELi4ELi3ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi2ELi1ELi2ELi8ELi4ELi3ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi1ELi8ELi2ELi4ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi1ELi8ELi4ELi3ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4ELi0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm3 _ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 544,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3gm_plan _ZN15dsv41_x3gm_plan11plan_kernelEPKiiiiPiS2_S2_S2_S2_",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 38980,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi4ELi2ELi2ELi10ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16448,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi4ELi2ELi2ELi12ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 16448,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi4ELi2ELi8ELi8ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 16448,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi2ELi10ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi2ELi10ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi2ELi12ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi2ELi12ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi8ELi8ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 121,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi1ELi8ELi8ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi2ELi10ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi2ELi10ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 99,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi2ELi12ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi2ELi12ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 99,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi8ELi8ELi0EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 142,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld _ZN10dsv41_x3ld9ld_kernelILi2ELi8ELi2ELi8ELi8ELi3EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 32832,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_1_2_10",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_1_2_12",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_1_8_8",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 121,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_2_2_10",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_2_2_12",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dn_2_8_8",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_1_2_10",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_1_2_12",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_1_8_8",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 121,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_2_2_10",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_2_2_12",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_dnb_2_8_8",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_1_2_10",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 32848,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_1_2_12",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 32848,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_1_8_8",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 125,
                    static_: 32848,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_2_2_10",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 32848,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_2_2_12",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 32848,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3ld_epi dsv41_x3ld_epi_gu_2_8_8",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 32848,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi4ELi4ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 16640,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi4ELi4ELi2ELi12EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 16640,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi4ELi4ELi8ELi8EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 186,
                    static_: 16640,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi8ELi2ELi2ELi10EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 250,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi8ELi2ELi2ELi12EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 250,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3pf _ZN10dsv41_x3pf9pf_kernelILi2ELi8ELi2ELi8ELi8EEEvPK6__halfS3_PKlS5_PKiS7_S7_S7_S7_Pfiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 185,
                    static_: 32896,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi10ELi2ELi4ELi2EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi10ELi2ELi4ELi3EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi10ELi2ELi8ELi1EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi12ELi2ELi4ELi2EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi12ELi2ELi4ELi3EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi12ELi2ELi8ELi1EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi16ELi2ELi4ELi2EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 172,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi16ELi2ELi4ELi3EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi16ELi2ELi8ELi1EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi4ELi2ELi4ELi2EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 183,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi4ELi2ELi4ELi3EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi4ELi2ELi8ELi1EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 178,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi6ELi2ELi4ELi2EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi6ELi2ELi4ELi3EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi6ELi2ELi8ELi1EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 233,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi8ELi2ELi4ELi2EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 205,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi8ELi2ELi4ELi3EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_linear_kernelILi8ELi2ELi8ELi1EEEvNS_8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 201,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_x3seg _ZN11dsv41_x3seg17seg_rot_in_kernelENS_8RotTableE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 32,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The deepseek_b_132 receipts.
///
/// Upstream: `measurements/deepseek_b_132.zig:3  pub const records`.
fn deepseek_b_132() -> [Override; 257] {
    [
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 117,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 117,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 117,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi2ELb1ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 117,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn11attn_kernelILi4ELb1ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb0ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb0ELb1ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb0ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 90,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi2ELb1ELb1ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 90,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb0ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb0ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 238,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_attn _ZN10dsv41_attn12split_kernelILi4ELb1ELb1ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_engram_gate _ZN17dsv41_engram_gate16gate_copy_kernelEPxiiPKhxPhxxi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 8,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue12carry_kernelEPKtxPKiiiPf",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue15ds_cands_kernelEPKfxiiiPf",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 2080,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue15ds_stage_kernelEPKxiPxPiiiixiiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue16cast_bf16_kernelEPKfPtx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue16embed_sum_kernelEPKtiiiPt",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue16pick_pack_kernelEPKfPKxixPd",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue16positions_kernelEiiPiPxS0_",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue16vs_choose_kernelEPKfiiiiyxidddPx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 60,
                    static_: 24576,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue16widen_f32_kernelEPKtPfx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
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
            name: "dsv41_glue _ZN10dsv41_glue17embed_send_kernelEPKxiPKtxiiPt",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue17kit_logits_kernelEPfx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue17pick_merge_kernelEPKdiiPKxxPx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue18gather_cols_kernelEPKtiiiPt",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue18kit_weights_kernelEPKfPfx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue20ds_stage_rows_kernelEPKxS1_iPxPiiiiiiiiiii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue20positions_dev_kernelEPKiiPiPxS2_",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_glue _ZN10dsv41_glue21ds_accept_rows_kernelEPKxS1_S1_iPx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kv_glue kv_norm_store",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 1056,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit11pack_kernelENS_8PackArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 2336,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit12dense_kernelENS_9DenseArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit13gather_kernelEPKhjPKjjPh",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit15hist_tok_kernelENS_8HistArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit16dedup_tok_kernelENS_9DedupArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit17dedup_mark_kernelENS_9DedupArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit17dedup_pack_kernelENS_9DedupArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 2336,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit18dedup_flags_kernelENS_9DedupArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_kvsplit _ZN13dsv41_kvsplit18hist_gather_kernelENS_8HistArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_l2pace _ZN12dsv41_l2pace12paced_kernelEPKlijmm",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_l2pf _ZN6tfl2pf15segments_kernelILb0EEEvPKlij",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_l2pf _ZN6tfl2pf15segments_kernelILb1EEEvPKlij",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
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
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi10ELi2ELi4ELi2ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi10ELi2ELi4ELi3ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 159,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi10ELi2ELi8ELi1ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi10ELi2ELi8ELi1ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi12ELi2ELi4ELi2ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 245,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi12ELi2ELi4ELi3ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi12ELi2ELi8ELi1ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 160,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi12ELi2ELi8ELi1ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 245,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi4ELi2ELi4ELi2ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi4ELi2ELi4ELi3ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 136,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi4ELi2ELi8ELi1ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 136,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi4ELi2ELi8ELi1ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi6ELi2ELi4ELi2ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi6ELi2ELi4ELi3ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 147,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi6ELi2ELi8ELi1ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 147,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi6ELi2ELi8ELi1ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 241,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi8ELi2ELi4ELi2ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 239,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi8ELi2ELi4ELi3ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 145,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi8ELi2ELi8ELi1ELi1EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 145,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin213lanesc_kernelILi8ELi2ELi8ELi1ELi2EEEvN11dsv41_x3seg8LinTableEii",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 239,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi10ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi10ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi10ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 174,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi12ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi12ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi12ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 174,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi14ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi14ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi14ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 173,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi14ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 173,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi16ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi16ELi2ELi2ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi16ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi16ELi2ELi4ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi16ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 170,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi16ELi2ELi8ELb1EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 170,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi2ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi2ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi2ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 173,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi3ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi3ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi3ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 171,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi4ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi4ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi4ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 173,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi5ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi5ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi5ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 170,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi6ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi6ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 167,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi6ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 170,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi7ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi7ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi7ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 174,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi8ELi2ELi2ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 16,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi8ELi2ELi4ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_lin2 _ZN10dsv41_lin214linear2_kernelILi8ELi2ELi8ELb0EEEvPK6__halfPKjxxS3_S3_PviPfPiiiiiPKi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 170,
                    static_: 16,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc11coef_kernelENS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 18048,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi1ELb1ELb0ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 20496,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi1ELb1ELb0ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 20656,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi1ELb1ELb0ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 21392,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi1ELb1ELb0ELb1ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 21552,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi2ELb1ELb0ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 20496,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi2ELb1ELb0ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 20656,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi2ELb1ELb0ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 89,
                    static_: 21392,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb0ELi2ELb1ELb0ELb1ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 21552,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb0ELb1ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 20496,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb0ELb1ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 94,
                    static_: 20656,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb1ELb0ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 20496,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb1ELb0ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 20656,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb1ELb0ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 124,
                    static_: 21392,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc _ZN9dsv41_mhc15boundary_kernelILb1ELi2ELb1ELb0ELb1ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 21552,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb0ELi1ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb0ELi1ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb0ELi2ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 150,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb0ELi2ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb1ELi2ELb0ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 141,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb1ELi2ELb0ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 143,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb1ELi2ELb1ELb0EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 141,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_mhc_pf _ZN12dsv41_mhc_pf11site_kernelILb1ELi2ELb1ELb1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 143,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 133,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 244,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 87,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 136,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 133,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd10pfd_kernelILi10ELb1ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd18pfd_dequant_kernelILi10ELb0EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 10752,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k10 _ZN9dsv41_pfd18pfd_dequant_kernelILi10ELb1EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 33,
                    static_: 10752,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 133,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 244,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 87,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 134,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 90,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 134,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd18pfd_dequant_kernelILi12ELb0EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 11264,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k12 _ZN9dsv41_pfd18pfd_dequant_kernelILi12ELb1EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 11264,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k16 _ZN9dsv41_pfd18pfd_dequant_kernelILi16ELb0EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 12288,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 242,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb0ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi2EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi128ELi2ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 134,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi128ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 240,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi64ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 132,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd10pfd_kernelILi8ELb1ENS_3CfgILi64ELi2ELi2ELi2ELi4EEEEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd18pfd_dequant_kernelILi8ELb0EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfdense_k8 _ZN9dsv41_pfd18pfd_dequant_kernelILi8ELb1EEEvPKjxxP6__halfi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 10240,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue13counts_kernelEPKiiPKxiiPi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue15gm_picks_kernelEPKiPKfiiiPiPf",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue16cand_keys_kernelEPKixiiiPi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue16ring_copy_kernelEPKhiPhixxx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue16widen_cat_kernelEPKtS1_iiPf",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue17width_mask_kernelEPKixS1_iiPi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pfglue _ZN12dsv41_pfglue19f64_bf16_f32_kernelEPKdPfx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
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
            name: "dsv41_pfglue _ZN12dsv41_pfglue20top_positions_kernelEPKxxiiPi",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 9244,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pointwise _ZN15dsv41_pointwise10add_kernelEPfPKfx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_pointwise _ZN15dsv41_pointwise13swiglu_kernelEPKfxS1_xPfxif",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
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
            name: "dsv41_pointwise _ZN15dsv41_pointwise15add_bf16_kernelEPKfS1_P13__nv_bfloat16x",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi16ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 199,
                    static_: 32772,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi16ELi4ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 216,
                    static_: 32772,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi16ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 122,
                    static_: 32772,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi16ELi8ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 177,
                    static_: 32772,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi1ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 84,
                    static_: 2052,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi1ELi4ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 2052,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi1ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 84,
                    static_: 2052,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi1ELi8ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 2052,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi2ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 4100,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi2ELi4ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 86,
                    static_: 4100,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi2ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 4100,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi2ELi8ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 86,
                    static_: 4100,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi4ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 88,
                    static_: 8196,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi4ELi4ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 90,
                    static_: 8196,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi4ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 84,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi4ELi8ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 80,
                    static_: 8196,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi8ELi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 109,
                    static_: 16388,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi8ELi4ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 116,
                    static_: 16388,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi8ELi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 91,
                    static_: 16388,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg11gemv_kernelILi8ELi8ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 105,
                    static_: 16388,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi16ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 210,
                    static_: 5636,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi16ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 10244,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi16ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 20484,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi16ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 170,
                    static_: 40964,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi1ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 92,
                    static_: 10244,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi1ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 100,
                    static_: 20484,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi1ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 100,
                    static_: 40964,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi1ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 101,
                    static_: 40964,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi2ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 110,
                    static_: 10244,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi2ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 111,
                    static_: 20484,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi2ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 111,
                    static_: 40964,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi2ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 40964,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi4ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 191,
                    static_: 10244,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi4ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 192,
                    static_: 20484,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi4ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 205,
                    static_: 40964,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi4ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 40964,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi8ELi1EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 142,
                    static_: 5636,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi8ELi2EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 10244,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi8ELi4EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 140,
                    static_: 20484,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_router_gemv _ZN8dsv41_rg13narrow_kernelILi8ELi8EEEvNS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 142,
                    static_: 40964,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_sampling _ZN14dsv41_sampling11pack_kernelEPKfPKxiiPf",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_sampling _ZN14dsv41_sampling12stats_kernelEPKfxidPd",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 264,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_sampling dsv41_sampling_stats_fin",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_sampling dsv41_sampling_stats_max",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_sampling dsv41_sampling_stats_sum",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_topk _ZN10dsv41_topk11topk_kernelENS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 3232,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_topk_b _ZN10dsv41_topk13topk_b_kernelENS_4ArgsE",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 3232,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "dsv41_topk_keys _ZN15dsv41_topk_keys11topk_kernelEPKfxiiPfPx",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9232,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The glm_sampling_132 receipts.
///
/// Upstream: `measurements/glm_sampling_132.zig:3  pub const records`.
fn glm_sampling_132() -> [Override; 4] {
    [
        Override {
            name: "glm_glue tf_glm_top1",
            usage: [
                Usage {
                    regs: 29,
                    static_: 8192,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 8192,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 8192,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 8192,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 8192,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "sample tf_draw",
            usage: [
                Usage {
                    regs: 52,
                    static_: 9752,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9752,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9752,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9752,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9752,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "sample tf_grammar_mask",
            usage: [
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "sample tf_logprob_rows",
            usage: [
                Usage {
                    regs: 27,
                    static_: 520,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 520,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 520,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 520,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 520,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The qwen_lanes_132 receipts.
///
/// Upstream: `measurements/qwen_lanes_132.zig:3  pub const records`.
fn qwen_lanes_132() -> [Override; 28] {
    [
        Override {
            name: "qwen35 tf_q35_attn_merge",
            usage: [
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_conv_commit",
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
        },
        Override {
            name: "qwen35 tf_q35_gdn_chain",
            usage: [
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_gdn_pre",
            usage: [
                Usage {
                    regs: 50,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 52,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 52,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_gdn_slots_1",
            usage: [
                Usage {
                    regs: 56,
                    static_: 5120,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 5120,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 55,
                    static_: 5120,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 5120,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 5120,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_gdn_slots_16",
            usage: [
                Usage {
                    regs: 150,
                    static_: 33792,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 149,
                    static_: 33792,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 149,
                    static_: 33792,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 112,
                    static_: 33792,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 112,
                    static_: 33792,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_gdn_slots_2",
            usage: [
                Usage {
                    regs: 64,
                    static_: 9216,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9216,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 9216,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 9216,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 9216,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_gdn_slots_4",
            usage: [
                Usage {
                    regs: 72,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_gdn_slots_8",
            usage: [
                Usage {
                    regs: 96,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 17408,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_tap",
            usage: [
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_attn_merge",
            usage: [
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_attn_partial",
            usage: [
                Usage {
                    regs: 72,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_bridge_code",
            usage: [
                Usage {
                    regs: 23,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_bridge_message",
            usage: [
                Usage {
                    regs: 25,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_bridge_read",
            usage: [
                Usage {
                    regs: 22,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_bridge_write",
            usage: [
                Usage {
                    regs: 28,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_dyn_conv_batch",
            usage: [
                Usage {
                    regs: 29,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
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
        },
        Override {
            name: "qwen35_draft tf_q35d_gather_rows",
            usage: [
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
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_mask_rows",
            usage: [
                Usage {
                    regs: 14,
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
        },
        Override {
            name: "qwen35_draft tf_q35d_norm_rope_batch",
            usage: [
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_sender_message",
            usage: [
                Usage {
                    regs: 25,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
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
            name: "qwen35_draft tf_q35d_senders",
            usage: [
                Usage {
                    regs: 15,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 15,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 15,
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
        },
        Override {
            name: "qwen35_draft tf_q35d_table",
            usage: [
                Usage {
                    regs: 40,
                    static_: 160,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 160,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 160,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 160,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 160,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_draft tf_q35d_transpose",
            usage: [
                Usage {
                    regs: 28,
                    static_: 2112,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 2112,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 2112,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 2112,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 2112,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_keep tf_q35k_apply",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_keep tf_q35k_compact",
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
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
        },
        Override {
            name: "qwen35_keep tf_q35k_conv",
            usage: [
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
                    regs: 24,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35k_compact8",
            usage: [
                Usage {
                    regs: 18,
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
                    regs: 22,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The qmm_prefill_132 receipts.
///
/// Upstream: `measurements/qmm_prefill_132.zig:3  pub const records`.
fn qmm_prefill_132() -> [Override; 2] {
    [
        Override {
            name: "qmm_prefill many bit-exact BF16 launch fusion",
            usage: [
                Usage {
                    regs: 172,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 172,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 172,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 1024,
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
        },
        Override {
            name: "qmm_prefill 2x2 bit-exact BF16 GB10 large tile",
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
                    regs: 220,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 220,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The exl3_grouped_132 receipts.
///
/// Upstream: `measurements/exl3_grouped_132.zig:3  pub const records`.
fn exl3_grouped_132() -> [Override; 3] {
    [
        Override {
            name: "exl3_experts tf_exl3_grouped_0",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_grouped_1",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_grouped_2",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The qwen_lanes_133 receipts.
///
/// Upstream: `measurements/qwen_lanes_133.zig:3  pub const records`.
fn qwen_lanes_133() -> [Override; 6] {
    [
        Override {
            name: "tf_q35_attn_rows8_mt2",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 36992,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 36992,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tf_q35_attn_rows8_mt2_whole",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 36992,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 248,
                    static_: 36992,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_partial",
            usage: [
                Usage {
                    regs: 202,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 202,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 168,
                    static_: 11648,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_rows",
            usage: [
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 6912,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_partial8",
            usage: [
                Usage {
                    regs: 219,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 219,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 228,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 207,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 207,
                    static_: 44672,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_rows8",
            usage: [
                Usage {
                    regs: 255,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 255,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 251,
                    static_: 39936,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The pending_133 receipts.
///
/// Upstream: `measurements/pending_133.zig:3  pub const records`.
fn pending_133() -> [Override; 127] {
    [
        Override {
            name: "moe tf_moe_topk_sigmoid_score_groups",
            usage: [
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 197,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 190,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 190,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_attn",
            usage: [
                Usage {
                    regs: 46,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 44,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 44,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 3616,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_conv_in",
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
                    regs: 43,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 43,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_conv_out",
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
            name: "ricursive_tp2_draft tf_rtp2d_embed",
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
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_f2b",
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
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_gather",
            usage: [
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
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
            name: "ricursive_tp2_draft tf_rtp2d_heads",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_kv_put",
            usage: [
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_merge",
            usage: [
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_rms",
            usage: [
                Usage {
                    regs: 32,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_silu",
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
                    regs: 19,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2_draft tf_rtp2d_topk",
            usage: [
                Usage {
                    regs: 32,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 64,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_embed",
            usage: [
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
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
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_lerp",
            usage: [
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_gate",
            usage: [
                Usage {
                    regs: 15,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_swiglu",
            usage: [
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_norm_add",
            usage: [
                Usage {
                    regs: 30,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_rank_sum",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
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
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_heads",
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_tp2 tf_rtp2_taps",
            usage: [
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_grouped_0",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_grouped_1",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 158,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_grouped_2",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 148,
                    static_: 32832,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_grouped_wide_2 (Inkling 2)",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_experts tf_exl3_gateup_capped (Inkling 2)",
            usage: [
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
            name: "inkling2_vision tf_ink2v_embed",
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
            ],
        },
        Override {
            name: "inkling2_vision tf_ink2v_rope",
            usage: [
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "vit tf_vit_pointwise_gamma (Inkling 2)",
            usage: [
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_mix",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_addnorm",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 128,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_qk",
            usage: [
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_attn",
            usage: [
                Usage {
                    regs: 67,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 69,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 69,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_merge",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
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
            ],
        },
        Override {
            name: "act_rows tf_swiglu_rows_expf (Inkling 2 DSpark)",
            usage: [
                Usage {
                    regs: 32,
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
            name: "inkling2 dspark tf_ink2_dsp_ctx",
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
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_rnn",
            usage: [
                Usage {
                    regs: 32,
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
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_vocab",
            usage: [
                Usage {
                    regs: 21,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 15,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 15,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_pick_merge",
            usage: [
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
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
            name: "exl3_grouped tf_ctl_exl3_grouped_old_0",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_grouped tf_ctl_exl3_grouped_old_1",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_grouped tf_ctl_exl3_grouped_old_2",
            usage: [
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 32896,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_ctl_glm_old_hc_finish",
            usage: [
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_ctl_glm_old_rmsnorm_1536",
            usage: [
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_ctl_glm_old_rmsnorm_4096",
            usage: [
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_ctl_glm_old_rmsnorm_512",
            usage: [
                Usage {
                    regs: 18,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_glm_hc_finish",
            usage: [
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 48,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_glm_rmsnorm_1536",
            usage: [
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 38,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_glm_rmsnorm_4096",
            usage: [
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "GLM BF16 tf_glm_rmsnorm_512",
            usage: [
                Usage {
                    regs: 18,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 16,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "act_rows tf_dconv_rows",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 37,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "act_rows tf_gate_l2_rows",
            usage: [
                Usage {
                    regs: 107,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 109,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 109,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 109,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 109,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "act_rows tf_gate_rows",
            usage: [
                Usage {
                    regs: 32,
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
        },
        Override {
            name: "act_rows tf_gate_rows, 16 rows or fewer",
            usage: [
                Usage {
                    regs: 32,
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
        },
        Override {
            name: "act_rows tf_group_sums_rows",
            usage: [
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 12,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "act_rows tf_swiglu_l2_rows",
            usage: [
                Usage {
                    regs: 109,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 118,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 121,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 121,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "act_rows tf_swiglu_rows",
            usage: [
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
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
        },
        Override {
            name: "act_rows tf_swiglu_rows, 16 rows or fewer",
            usage: [
                Usage {
                    regs: 33,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 35,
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
        },
        Override {
            name: "dense rows tf_dense_rows_scaled_1",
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
        },
        Override {
            name: "dense rows tf_dense_rows_scaled_16",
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
        },
        Override {
            name: "dense rows tf_dense_rows_scaled_32",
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
        },
        Override {
            name: "dense rows tf_dense_rows_scaled_4",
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
        },
        Override {
            name: "gdn_prep tf_gdn_prep_128",
            usage: [
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "gdn_prep tf_gdn_prep_128, 16 rows or fewer",
            usage: [
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 72,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 77,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "gdn_prep tf_gdn_prep_256",
            usage: [
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 145,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 145,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "gdn_prep tf_gdn_prep_256, 16 rows or fewer",
            usage: [
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 146,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 145,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 145,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "gdn_prep tf_gdn_prep_64",
            usage: [
                Usage {
                    regs: 44,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "gdn_prep tf_gdn_prep_64, 16 rows or fewer",
            usage: [
                Usage {
                    regs: 44,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "glm_glue tf_glm_chunks_16_fp8",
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
        },
        Override {
            name: "glm_glue tf_glm_chunks_32_fp8",
            usage: [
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
                Usage {
                    regs: 127,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 130,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 130,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "glm_glue tf_glm_lat_write_fp8",
            usage: [
                Usage {
                    regs: 26,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 28,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "norms tf_l2_rows",
            usage: [
                Usage {
                    regs: 48,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 64,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "norms tf_slerp_rows",
            usage: [
                Usage {
                    regs: 113,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 113,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qk_rows tf_qk_rows at dim 128",
            usage: [
                Usage {
                    regs: 30,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qk_rows tf_qk_rows at dim 256",
            usage: [
                Usage {
                    regs: 30,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qk_rows tf_qk_rows at dim 64",
            usage: [
                Usage {
                    regs: 30,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 29,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qk_rows tf_qk_rows_l2 at dim 256",
            usage: [
                Usage {
                    regs: 30,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 64,
                    bound: 512,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qk_rows tf_qk_rows_w",
            usage: [
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_partial_contiguous",
            usage: [
                Usage {
                    regs: 48,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 48,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 39,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_partial_legacy",
            usage: [
                Usage {
                    regs: 54,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 46,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35 tf_q35_attn_partial_paged",
            usage: [
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_bf16_rows tf_q35_dense_bf16",
            usage: [
                Usage {
                    regs: 34,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 42,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_bf16_rows tf_q35_embed_bf16",
            usage: [
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 16,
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
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_partial8_contiguous",
            usage: [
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
                    regs: 56,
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
            ],
        },
        Override {
            name: "qwen35_kv8 tf_q35_attn_partial8_legacy",
            usage: [
                Usage {
                    regs: 60,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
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
            name: "qwen35_kv8 tf_q35_attn_partial8_paged",
            usage: [
                Usage {
                    regs: 61,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 62,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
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
            name: "tree_round tf_round_bf16_argmax",
            usage: [
                Usage {
                    regs: 25,
                    static_: 3072,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 3072,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 3072,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 3072,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 23,
                    static_: 3072,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tree_round tf_round_gather_rows",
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
        },
        Override {
            name: "tree_round tf_round_keep_head",
            usage: [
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
                Usage {
                    regs: 20,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "tree_round tf_round_keep_rows",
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
        },
        Override {
            name: "tree_round tf_tree_round_match",
            usage: [
                Usage {
                    regs: 25,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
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
            name: "w4a8_prefill tf_w4a8_prefill",
            usage: [
                Usage {
                    regs: 216,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 216,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 216,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 136,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 136,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "w4a8_prefill tf_w4a8_quantize",
            usage: [
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 27,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qmm_group MLP128",
            usage: [
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 0,
                    static_: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 54,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "qwen35_keep tf_q35k_apply_pend",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_chunks_r16",
            usage: [
                Usage {
                    regs: 76,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 126,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_chunks_split_r16",
            usage: [
                Usage {
                    regs: 74,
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
                    regs: 120,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 120,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_merge_part",
            usage: [
                Usage {
                    regs: 30,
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
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 34,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_absorb_q_128",
            usage: [
                Usage {
                    regs: 56,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 56,
                    static_: 512,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_expand_v_128",
            usage: [
                Usage {
                    regs: 96,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 96,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_rope",
            usage: [
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 26,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 32,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "mla tf_mla_gate",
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
            name: "exl3_experts tf_exl3_plan_finish_after",
            usage: [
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
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive tf_rc_embed",
            usage: [
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive tf_rc_add_norm",
            usage: [
                Usage {
                    regs: 80,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 79,
                    static_: 32,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive tf_rc_gate",
            usage: [
                Usage {
                    regs: 15,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 14,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive tf_rc_silu_clamp",
            usage: [
                Usage {
                    regs: 17,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 18,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 19,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_prep tf_rc_prep",
            usage: [
                Usage {
                    regs: 32,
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
                    regs: 36,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "ricursive_prep tf_rc_prep_rows",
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
        },
        Override {
            name: "window attention wattn_kernel<128, 8, 2, 8>",
            usage: [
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
                Usage {
                    regs: 222,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 218,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 218,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "window attention tf_window_prompt_h2_pg",
            usage: [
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
                Usage {
                    regs: 222,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 231,
                    static_: 0,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_qk_many",
            usage: [
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 30,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
                Usage {
                    regs: 32,
                    static_: 128,
                    bound: 64,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_attn_many",
            usage: [
                Usage {
                    regs: 75,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 76,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 58,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 58,
                    static_: 48192,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_merge_many",
            usage: [
                Usage {
                    regs: 32,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 36,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 40,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_ctx_many",
            usage: [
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
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_rnn_many",
            usage: [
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
                Usage {
                    regs: 39,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_pick_many",
            usage: [
                Usage {
                    regs: 23,
                    static_: 256,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 256,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 256,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 256,
                    bound: 1024,
                    ..Usage::default()
                },
                Usage {
                    regs: 25,
                    static_: 256,
                    bound: 1024,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "inkling2 dspark tf_ink2_dsp_vocab_rows",
            usage: [
                Usage {
                    regs: 32,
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
            name: "inkling2 dspark tf_ink2_dsp_pick_rows",
            usage: [
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 0,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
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
            name: "inkling2 dspark tf_ink2_mini_hidden",
            usage: [
                Usage {
                    regs: 30,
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
                Usage {
                    regs: 31,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 31,
                    static_: 5120,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_group5_8_2_4",
            usage: [
                Usage {
                    regs: 195,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 166,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_group5_8_2_8",
            usage: [
                Usage {
                    regs: 160,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 128,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_group5_10_2_4",
            usage: [
                Usage {
                    regs: 194,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 164,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_group5_10_2_8",
            usage: [
                Usage {
                    regs: 189,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 185,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 185,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 156,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_group5_12_2_4",
            usage: [
                Usage {
                    regs: 194,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 196,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 162,
                    static_: 128,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_group5_12_2_8",
            usage: [
                Usage {
                    regs: 187,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 187,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 187,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
                Usage {
                    regs: 155,
                    static_: 128,
                    bound: 256,
                    ..Usage::default()
                },
            ],
        },
        Override {
            name: "exl3_linear tf_exl3_rot_group5",
            usage: [
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 24,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
                Usage {
                    regs: 22,
                    static_: 0,
                    bound: 128,
                    ..Usage::default()
                },
            ],
        },
    ]
}

/// The first table entry named `name`.
fn find(table: &[Override], name: &str) -> Option<[Usage; SMS.len()]> {
    table.iter().find(|r| r.name == name).map(|r| r.usage)
}

/// A launch's usage under a later nvcc, by name and release.
///
/// Upstream: `pending_132.zig:6  pub fn lookup`.
pub fn lookup(name: &str, release: Nvcc) -> Option<[Usage; SMS.len()]> {
    if release.major > 13 || (release.major == 13 && release.minor >= 4) {
        if let Some(u) = find(&mhc_overrides(), name) {
            return Some(u);
        }
    }
    if release.major == 13 && release.minor == 3 {
        if let Some(u) = find(&qwen_lanes_133(), name) {
            return Some(u);
        }
        if let Some(u) = find(&pending_133(), name) {
            return Some(u);
        }
    }
    if release.major < 13 || (release.major == 13 && release.minor < 2) {
        return None;
    }
    find(&qwen_decode_132(), name)
        .or_else(|| find(&deepseek_a_132(), name))
        .or_else(|| find(&deepseek_b_132(), name))
        .or_else(|| find(&glm_sampling_132(), name))
        .or_else(|| find(&qwen_lanes_132(), name))
        .or_else(|| find(&qmm_prefill_132(), name))
        .or_else(|| find(&exl3_grouped_132(), name))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the release gates
    /// and a name from each side.
    #[test]
    fn the_release_gates_select_their_tables() {
        let at_132 = Nvcc {
            major: 13,
            minor: 2,
        };
        let at_133 = Nvcc {
            major: 13,
            minor: 3,
        };
        let at_134 = Nvcc {
            major: 13,
            minor: 4,
        };
        let early = Nvcc {
            major: 13,
            minor: 1,
        };
        let a_132 = qwen_decode_132()[0].name;
        assert!(lookup(a_132, at_132).is_some());
        assert_eq!(lookup(a_132, early), None);
        let a_133 = qwen_lanes_133()[0].name;
        assert!(lookup(a_133, at_133).is_some());
        assert_eq!(lookup(a_133, at_132), None);
        let a_134 = mhc_overrides()[0].name;
        assert!(lookup(a_134, at_134).is_some());
        assert_eq!(lookup("not a launch", at_134), None);
    }
}
