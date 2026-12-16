//! Unlimited-OCR-2's image-encoder attention launch (zig/tests/contract/metal_uocr_vision_attn.zig).
//!
//! Port of `zig/src/core/contract/uocr_vision_attn_records.zig` (5 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "uocr vision attention uv_attention",
    threads: 128,
    tg_memory: 24576,
    reserved: 128,
    m1: 128,
    m2: 128,
    ..MetalLaunch::DEFAULT
}];
