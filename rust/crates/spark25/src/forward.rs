//! Spark2.5 on CUDA: prompt chunks and decode windows through the shared
//! operators, the reference's fp32 residual.
//!
//! Port of the host-testable cache geometry of `zig/src/families/spark25/forward.zig`
//! (475 lines; the CUDA launches and graph capture are skipped). The two host tests
//! (forward.zig:463 and :469) are mirrored here.

use tensorfold_core::kv_groups::{Group, Kind};
use tensorfold_core::kv_pool;

use crate::config::{full, Geometry};

/// Rows a prompt chunk takes.
pub const PROMPT_ROWS: usize = 512;
/// Rows a decode forward takes over every stream's window.
pub const ROUND_ROWS: usize = 128;
/// Rows a decode attention call takes: its partials' scratch is sized for this many.
pub const ATTEND_ROWS: usize = 16;
/// A sliding layer's ring: the window and a prompt chunk, so a chunk's writes
/// never reach keys its first row reads.
pub const RING: usize = crate::config::WINDOW + PROMPT_ROWS;
/// Positions a full layer's page holds (`window_attention.page_unit`).
pub const PAGE_TOKENS: usize = 256;

/// A stream's rows in one forward: its cache slot, first position, tokens.
///
/// Upstream: `forward.zig:27  pub const Chain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chain<'a> {
    pub slot: usize,
    pub p0: usize,
    pub tokens: &'a [u32],
}

/// Bytes one stream's caches take.
///
/// Upstream: `forward.zig:81  Model.streamBytes`.
#[must_use]
pub fn stream_bytes(geo: Geometry, layers: usize, context: usize) -> usize {
    let mut total = 0usize;
    for i in 0..layers {
        total += 2 * (if full(i) { context } else { RING }) * geo.kv_width() * 2;
    }
    total
}

/// Full attention layers among `layers` (`forward.zig:118  fn fullLayers`).
#[must_use]
pub fn full_layers(layers: usize) -> usize {
    (0..layers).filter(|&i| full(i)).count()
}

/// bf16 elements a page id steps in one full layer's K (or V) region:
/// page_tokens rows of its kv heads (`forward.zig:114  pub fn pageElems`).
#[must_use]
pub fn page_elems(geo: Geometry) -> usize {
    PAGE_TOKENS * geo.kv_width()
}

/// Bytes a page holds over every full layer's K and V
/// (`forward.zig:125  pub fn pageBytes`).
#[must_use]
pub fn page_bytes(geo: Geometry, layers: usize) -> u64 {
    (full_layers(layers) * 2 * page_elems(geo) * 2) as u64
}

/// Table entries a slot: the pages its context takes
/// (`forward.zig:108  pub fn perSlot`).
#[must_use]
pub fn per_slot(context: usize) -> usize {
    context.div_ceil(PAGE_TOKENS)
}

/// What the host's pool plans: a stream's sliding rings and table row fixed,
/// a token its full layers' rows (`forward.zig:130  Model.layout`).
#[must_use]
pub fn layout(geo: Geometry, layers: usize, context: usize) -> kv_pool::Layout {
    let nfull = full_layers(layers);
    let fixed: u64 = (per_slot(context) * 4
        + (layers - nfull) * 2 * RING * geo.kv_width() * 2) as u64;
    let row: u64 = (2 * geo.kv_width() * 2) as u64;
    let mut l = kv_pool::Layout::of_rows(
        Group {
            kind: Kind::Full,
            row,
            layers: nfull as u32,
        },
        PAGE_TOKENS as u32,
        fixed,
        0,
    );
    if layers > nfull {
        l.window = Some(Group {
            kind: Kind::Window,
            row,
            layers: (layers - nfull) as u32,
        });
    }
    l
}

/// The pool layout's bytes one token adds across every paged layer.
#[must_use]
pub fn layout_token_bytes(geo: Geometry, layers: usize) -> u64 {
    (2 * geo.kv_width() * 2 * full_layers(layers)) as u64
}

/// Bytes a page holds under `layout` (`Layout.pageBytes`).
#[must_use]
pub fn layout_page_bytes(geo: Geometry, layers: usize) -> u64 {
    layout_token_bytes(geo, layers) * PAGE_TOKENS as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SPARK4B;

    #[test]
    fn a_streams_caches_three_rings_of_1024_a_full_layers_context() {
        // Mirrors forward.zig:463.
        assert_eq!(1024, RING);
        let one = stream_bytes(SPARK4B, 4, 4096);
        assert_eq!(2 * (3 * 1024 + 4096) * 1024 * 2, one);
    }

    #[test]
    fn a_pages_bytes_the_pools_layout_and_the_kernels_stride_agree() {
        // Mirrors forward.zig:469.
        let geo = SPARK4B;
        let layers = geo.layers;
        assert_eq!(
            page_bytes(geo, layers),
            layout(geo, layers, 4096).page_bytes()
        );
        assert_eq!(
            page_bytes(geo, layers),
            layout_page_bytes(geo, layers)
        );
    }
}
