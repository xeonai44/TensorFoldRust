//! Decode attention usage supplied from nvcc 13.3; other compiler releases remain unmeasured.
//!
//! Port of `zig/src/core/contract/qwen_lanes_133.zig` (10 lines).

use crate::contract::limits::Usage;
use crate::contract::registry_shared_attention::Override;

pub const RECORDS: &[Override] = &[
    Override { name: "tf_q35_attn_rows8_mt2", usage: [Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, bound: 0, ..Usage::DEFAULT }, Usage { regs: 248, static_: 36992, bound: 128, ..Usage::DEFAULT }, Usage { regs: 248, static_: 36992, bound: 128, ..Usage::DEFAULT }] },
    Override { name: "tf_q35_attn_rows8_mt2_whole", usage: [Usage { regs: 0, static_: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, ..Usage::DEFAULT }, Usage { regs: 0, static_: 0, ..Usage::DEFAULT }, Usage { regs: 248, static_: 36992, bound: 128, ..Usage::DEFAULT }, Usage { regs: 248, static_: 36992, bound: 128, ..Usage::DEFAULT }] },
    Override { name: "qwen35 tf_q35_attn_partial", usage: [Usage { regs: 202, static_: 11648, bound: 128, ..Usage::DEFAULT }, Usage { regs: 202, static_: 11648, bound: 128, ..Usage::DEFAULT }, Usage { regs: 202, static_: 11648, bound: 128, ..Usage::DEFAULT }, Usage { regs: 168, static_: 11648, bound: 128, ..Usage::DEFAULT }, Usage { regs: 168, static_: 11648, bound: 128, ..Usage::DEFAULT }] },
    Override { name: "qwen35 tf_q35_attn_rows", usage: [Usage { regs: 255, static_: 6912, bound: 256, ..Usage::DEFAULT }, Usage { regs: 255, static_: 6912, bound: 256, ..Usage::DEFAULT }, Usage { regs: 255, static_: 6912, bound: 256, ..Usage::DEFAULT }, Usage { regs: 255, static_: 6912, bound: 256, ..Usage::DEFAULT }, Usage { regs: 255, static_: 6912, bound: 256, ..Usage::DEFAULT }] },
    Override { name: "qwen35_kv8 tf_q35_attn_partial8", usage: [Usage { regs: 219, static_: 44672, bound: 128, ..Usage::DEFAULT }, Usage { regs: 219, static_: 44672, bound: 128, ..Usage::DEFAULT }, Usage { regs: 228, static_: 44672, bound: 128, ..Usage::DEFAULT }, Usage { regs: 207, static_: 44672, bound: 128, ..Usage::DEFAULT }, Usage { regs: 207, static_: 44672, bound: 128, ..Usage::DEFAULT }] },
    Override { name: "qwen35_kv8 tf_q35_attn_rows8", usage: [Usage { regs: 255, static_: 39936, bound: 256, ..Usage::DEFAULT }, Usage { regs: 255, static_: 39936, bound: 256, ..Usage::DEFAULT }, Usage { regs: 255, static_: 39936, bound: 256, ..Usage::DEFAULT }, Usage { regs: 251, static_: 39936, bound: 256, ..Usage::DEFAULT }, Usage { regs: 251, static_: 39936, bound: 256, ..Usage::DEFAULT }] },
];

