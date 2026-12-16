//! Inkling 2 Mini f32 GPU sampler launches (zig/tests/contract/metal_inkling2_sample.zig).
//!
//! Port of `zig/src/core/contract/inkling2_sample_metal_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 sample tf_sample_full_f32",
        threads: 1024,
        tg_memory: 9760,
        reserved: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 sample tf_sample_full_ids_f32",
        threads: 1024,
        tg_memory: 9760,
        reserved: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 sample tf_topk_slices_f32",
        threads: 512,
        tg_memory: 12304,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 sample tf_ink2_topk_rule_f32",
        threads: 64,
        tg_memory: 17168,
        reserved: 64,
        m1: 64,
        m2: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 sample tf_ink2_topk_rule_ids_f32",
        threads: 64,
        tg_memory: 17168,
        reserved: 64,
        m1: 64,
        m2: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 sample tf_ink2_rule_1024_f32",
        threads: 1024,
        tg_memory: 13472,
        reserved: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 sample tf_ink2_rule_1024_ids_f32",
        threads: 1024,
        tg_memory: 13472,
        reserved: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];
