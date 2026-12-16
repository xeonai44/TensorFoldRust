//! MiniMax-M3.1-Flash's Metal launches, one file a kernel group.
//!
//! Port of `zig/src/core/contract/minimax_records.zig` (7 lines). The four
//! groups are chained by a function: Rust cannot concatenate const slices.

use crate::contract::limits::MetalLaunch;
use crate::contract::{
    minimax_draft_records, minimax_glue_records, minimax_nax_records, minimax_route_records,
};

/// The four kernel groups' launches, chained in upstream's order.
pub fn records() -> Vec<MetalLaunch> {
    [
        minimax_glue_records::RECORDS,
        minimax_route_records::RECORDS,
        minimax_nax_records::RECORDS,
        minimax_draft_records::RECORDS,
    ]
    .concat()
}

#[test]
fn minimax_m3_1_flashs_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(&records(), true), 0);
}
