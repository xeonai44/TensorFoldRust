//! Unlimited-OCR-2's image-encoder glue launches (zig/tests/contract/metal_uocr_vision_glue.zig).
//!
//! Port of `zig/src/core/contract/uocr_vision_glue_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "uocr vision add uv_add",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision bias uv_bias",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision norm uv_layer_norm",
        threads: 256,
        tg_memory: 144,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision GELU uv_gelu",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision quick GELU uv_quick_gelu",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision concat uv_concat",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision CLIP embed uv_clip_embed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
];
