//! nvcc 13.2 for the grouped EXL3 experts: main's records on sm_80 to sm_89, whose code is main's; sm_12x pending.
//!
//! Port of `zig/src/core/contract/exl3_grouped_132.zig` (7 lines).

use crate::contract::limits::Usage;
use crate::contract::registry_shared_attention::Override;

pub const RECORDS: &[Override] = &[
    Override { name: "exl3_experts tf_exl3_grouped_0", usage: [Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }] },
    Override { name: "exl3_experts tf_exl3_grouped_1", usage: [Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }] },
    Override { name: "exl3_experts tf_exl3_grouped_2", usage: [Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 128, static_: 32832, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }] },
];

