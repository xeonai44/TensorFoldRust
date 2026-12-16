//! Unlimited-OCR-2's image-encoder map launches (zig/tests/contract/metal_uocr_vision_maps.zig).
//!
//! Port of `zig/src/core/contract/uocr_vision_maps_records.zig` (8 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "uocr vision convolution rows uv_im2col",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision windows uv_window",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision windows back uv_unwindow_add",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "uocr vision relative positions uv_rel_pos",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
];
