//! nvcc 13.2 usage measured on the candidate; 13.0 remains unmeasured for these launches.
//!
//! Port of `zig/src/core/contract/glm_sampling_132.zig` (8 lines).

use crate::contract::limits::Usage;
use crate::contract::registry_shared_attention::Override;

pub const RECORDS: &[Override] = &[
    Override { name: "glm_glue tf_glm_top1", usage: [Usage { regs: 29, static_: 8192, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 30, static_: 8192, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 30, static_: 8192, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 36, static_: 8192, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 36, static_: 8192, bound: 1024, ..Usage::DEFAULT }] },
    Override { name: "sample tf_draw", usage: [Usage { regs: 52, static_: 9752, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 64, static_: 9752, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 64, static_: 9752, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 64, static_: 9752, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 64, static_: 9752, bound: 1024, ..Usage::DEFAULT }] },
    Override { name: "sample tf_grammar_mask", usage: [Usage { regs: 28, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 26, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 26, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 17, static_: 0, bound: 256, ..Usage::DEFAULT }, Usage { regs: 17, static_: 0, bound: 256, ..Usage::DEFAULT }] },
    Override { name: "sample tf_logprob_rows", usage: [Usage { regs: 27, static_: 520, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 28, static_: 520, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 28, static_: 520, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 40, static_: 520, bound: 1024, ..Usage::DEFAULT }, Usage { regs: 40, static_: 520, bound: 1024, ..Usage::DEFAULT }] },
];

