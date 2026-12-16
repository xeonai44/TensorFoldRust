//! Inkling 2 Small Metal launches (zig/tests/contract/metal_inkling2_small.zig).
//!
//! Port of `zig/src/core/contract/inkling2_small_metal_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 small embed_norm tf_ink2_small_embed_norm",
        threads: 256,
        tg_memory: 48,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 small ar tf_ink2_small_ar",
        threads: 256,
        tg_memory: 656,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 small conv_dynamic tf_ink2_small_conv_dynamic",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 small router tf_ink2_small_router",
        threads: 256,
        tg_memory: 4688,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 small logits tf_ink2_small_logits",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 small attention_partial tf_ink2_small_attention_partial",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 small capture_tap tf_ink2_small_capture_tap",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];
