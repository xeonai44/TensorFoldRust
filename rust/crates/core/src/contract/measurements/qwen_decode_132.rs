//! nvcc 13.2 usage measured on the candidate; 13.0 remains unmeasured for these launches.
//!
//! Port of `zig/src/core/contract/qwen_decode_132.zig` (10 lines).

use crate::contract::limits::Usage;
use crate::contract::registry_shared_attention::Override;

pub const RECORDS: &[Override] = &[
    Override { name: "tf_q35_argmax_merge", usage: [Usage { regs: 28, static_: 0, bound: 32, ..Usage::DEFAULT }, Usage { regs: 28, static_: 0, bound: 32, ..Usage::DEFAULT }, Usage { regs: 28, static_: 0, bound: 32, ..Usage::DEFAULT }, Usage { regs: 30, static_: 0, bound: 32, ..Usage::DEFAULT }, Usage { regs: 30, static_: 0, bound: 32, ..Usage::DEFAULT }] },
    Override { name: "tf_q35_argmax_slices", usage: [Usage { regs: 22, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 22, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 22, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 27, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 27, static_: 64, bound: 256, ..Usage::DEFAULT }] },
    Override { name: "tf_q35_norm", usage: [Usage { regs: 57, static_: 16416, bound: 256, ..Usage::DEFAULT }, Usage { regs: 48, static_: 16416, bound: 256, ..Usage::DEFAULT }, Usage { regs: 48, static_: 16416, bound: 256, ..Usage::DEFAULT }, Usage { regs: 48, static_: 16416, bound: 256, ..Usage::DEFAULT }, Usage { regs: 48, static_: 16416, bound: 256, ..Usage::DEFAULT }] },
    Override { name: "tf_q35_sums", usage: [Usage { regs: 32, static_: 0, bound: 64, ..Usage::DEFAULT }, Usage { regs: 42, static_: 0, bound: 64, ..Usage::DEFAULT }, Usage { regs: 40, static_: 0, bound: 64, ..Usage::DEFAULT }, Usage { regs: 40, static_: 0, bound: 64, ..Usage::DEFAULT }, Usage { regs: 40, static_: 0, bound: 64, ..Usage::DEFAULT }] },
    Override { name: "tf_topk_merge", usage: [Usage { regs: 24, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 22, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 22, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 36, static_: 64, bound: 256, ..Usage::DEFAULT }, Usage { regs: 36, static_: 64, bound: 256, ..Usage::DEFAULT }] },
    Override { name: "tf_topk_slices", usage: [Usage { regs: 24, static_: 16448, bound: 256, ..Usage::DEFAULT }, Usage { regs: 20, static_: 16448, bound: 256, ..Usage::DEFAULT }, Usage { regs: 20, static_: 16448, bound: 256, ..Usage::DEFAULT }, Usage { regs: 28, static_: 16448, bound: 256, ..Usage::DEFAULT }, Usage { regs: 28, static_: 16448, bound: 256, ..Usage::DEFAULT }] },
];

