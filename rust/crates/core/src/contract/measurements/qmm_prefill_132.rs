//! nvcc 13.2 five-SM receipts for Qwen prefill; nvcc 13.3 produced the same usage.
//!
//! Port of `zig/src/core/contract/qmm_prefill_132.zig` (6 lines).

use crate::contract::limits::Usage;
use crate::contract::registry_shared_attention::Override;

pub const RECORDS: &[Override] = &[
    Override { name: "qmm_prefill many bit-exact BF16 launch fusion", usage: [Usage { regs: 172, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 172, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 172, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 128, static_: 1024, bound: 256, ..Usage::DEFAULT }, Usage { regs: 128, static_: 0, bound: 256, ..Usage::DEFAULT }] },
    Override { name: "qmm_prefill 2x2 bit-exact BF16 GB10 large tile", usage: [Usage { regs: 255, static_: 0, bound: 128, ..Usage::DEFAULT }, Usage { regs: 255, static_: 0, bound: 128, ..Usage::DEFAULT }, Usage { regs: 255, static_: 0, bound: 128, ..Usage::DEFAULT }, Usage { regs: 220, static_: 0, bound: 128, ..Usage::DEFAULT }, Usage { regs: 220, static_: 0, bound: 128, ..Usage::DEFAULT }] },
];

