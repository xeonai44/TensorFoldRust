//! KV pages of the dense engine: 512 rows of every layer's keys and values,
//! the host pool's layout, a request's pages.
//!
//! Port of `zig/src/cuda_dense/pages.zig` (62 lines) and both inline walks,
//! over the already-ported core `kv_pool::Layout` and `kv_groups::Group`.

use tensorfold_core::kv_groups::{Group, Kind};
use tensorfold_core::kv_pool;

use crate::cuda_dense_recipe::Geometry;

/// Rows a page holds: one decode attention chunk (nemotron_attention.cu's PAGE).
///
/// Upstream: `pages.zig:7  pub const page_rows`.
pub const PAGE_ROWS: usize = 512;

/// The widest window a stream verifies: a request's pages hold that many rows past its prompt and reply.
///
/// Upstream: `pages.zig:9  pub const window`.
pub const WINDOW: usize = 16;

/// Pages that hold positions `[0, positions)`.
///
/// Upstream: `pages.zig:12  pub fn pagesOf`.
#[must_use]
pub fn pages_of(positions: usize) -> usize {
    positions.div_ceil(PAGE_ROWS)
}

/// Pages a request holds at most: its prompt, its reply and the verify window.
///
/// Upstream: `pages.zig:17  pub fn pagesFor`.
#[must_use]
pub fn pages_for(prompt: usize, max_new: usize) -> usize {
    pages_of(prompt + max_new + WINDOW)
}

/// Table entries a stream takes at a `context`-token window, its verify window included.
///
/// Upstream: `pages.zig:22  pub fn perSlot`.
#[must_use]
pub fn per_slot(context: usize) -> usize {
    pages_of(context + WINDOW)
}

/// bf16 elements a page holds: `[layer][K, V][512][kv width]`.
///
/// Upstream: `pages.zig:27  pub fn pageElems`.
#[must_use]
pub fn page_elems(g: &Geometry) -> usize {
    g.layers * 2 * PAGE_ROWS * g.kv_width()
}

/// Upstream: `pages.zig:31  pub fn pageBytes`.
#[must_use]
pub fn page_bytes(g: &Geometry) -> u64 {
    page_elems(g) as u64 * 2
}

/// Bytes of one stream at a whole `context`-token window: its pages and its table row.
///
/// Upstream: `pages.zig:36  pub fn streamBytes`.
#[must_use]
pub fn stream_bytes(g: &Geometry, context: usize) -> u64 {
    per_slot(context) as u64 * (page_bytes(g) + 4)
}

/// What the host's pool plans: a token's keys and values over every layer, a stream's table row fixed.
///
/// Upstream: `pages.zig:41  pub fn layout`.
#[must_use]
pub fn layout(g: &Geometry, context: usize) -> kv_pool::Layout {
    let row: u64 = 2 * g.kv_width() as u64 * 2;
    kv_pool::Layout::of_rows(
        Group {
            kind: Kind::Full,
            row,
            layers: g.layers as u32,
        },
        PAGE_ROWS as u32,
        per_slot(context) as u64 * 4,
        0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOTS: Geometry = Geometry {
        hidden: 1536,
        layers: 28,
        heads: 12,
        kv_heads: 2,
        head_dim: 128,
        vocab: 151936,
        eps: 1e-6,
        context: 131072,
        acc: 2048,
        wide: 17920,
        mid: 8960,
        theta: Some(1e6),
    };

    /// Mirrors `pages.zig:48`.
    #[test]
    fn dots_page_is_512_rows_of_28_layers_keys_and_values_at_2x128_dims_14_mib() {
        assert_eq!(28 * 2 * 512 * 256 * 2, page_bytes(&DOTS) as usize);
        assert_eq!(14_680_064, page_bytes(&DOTS));
        let l = layout(&DOTS, 32768);
        assert_eq!(page_bytes(&DOTS), l.page_bytes());
        assert_eq!(65 * 4, l.fixed_bytes);
        assert_eq!(65, l.pages((32768 + WINDOW) as u64));
        assert_eq!(65 * (14_680_064 + 4), stream_bytes(&DOTS, 32768));
    }

    /// Mirrors `pages.zig:58`.
    #[test]
    fn a_request_holds_its_prompt_its_reply_and_the_verify_window_in_whole_pages() {
        assert_eq!(1, pages_for(1, 1));
        assert_eq!(1, pages_for(400, 96));
        assert_eq!(2, pages_for(400, 97));
        assert_eq!(65, pages_for(32768, 0));
        assert_eq!(65, per_slot(32768));
        assert_eq!(1, per_slot(496));
        assert_eq!(2, per_slot(497));
    }
}
