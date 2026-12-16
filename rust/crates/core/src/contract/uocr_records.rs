//! Unlimited-OCR-2's Metal launches, one file a kernel group; the contract's
//! limits gate checks them in all_metal.
//!
//! Port of `zig/src/core/contract/uocr_records.zig` (2 lines). Upstream
//! concatenates the four groups at comptime; a Rust slice of consts cannot be
//! concatenated in a constant, so the chain is a function returning the
//! joined vector (the established shape for chained tables, as
//! `registry_zonos3::cuda_132`).

use crate::contract::limits::MetalLaunch;
use crate::contract::{
    uocr_decoder_records, uocr_vision_attn_records, uocr_vision_glue_records,
    uocr_vision_maps_records,
};

/// The four kernel groups' launches, chained in upstream's order.
pub fn records() -> Vec<MetalLaunch> {
    [
        uocr_vision_glue_records::RECORDS,
        uocr_vision_maps_records::RECORDS,
        uocr_vision_attn_records::RECORDS,
        uocr_decoder_records::RECORDS,
    ]
    .concat()
}
