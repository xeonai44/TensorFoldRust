//! Gemma 4's global K/V in core-pool pages: the host page geometry and
//! layout; the sliding layers keep their per-slot rings.
//!
//! Port of the host subset of `zig/src/families/gemma4/cuda_pages.zig` (135
//! lines): `tokens` `:7`, `perSlot` `:9`, `pageElems` `:13`, `ownLayers`
//! `:18`, `globalLayers` `:31`, `pageBytes` `:37` and `layout` `:41`. The
//! CUDA cache allocation, paging-table upload, attach and map paths stay
//! unported device gaps.

use tensorfold_core::kv_groups::{Group, Kind};
use tensorfold_core::kv_pool;

use crate::config::{self, Geometry};

/// Positions one page holds: the shared window-attention page unit
/// (`cuda_pages.zig:7  pub const tokens` = `window_attention.page_unit`).
pub const TOKENS: usize = 256;

/// Pages a slot of `context` positions needs: whole page table entries
/// (`cuda_pages.zig:9  pub fn perSlot`). Labelled equivalent: `div_ceil`
/// cannot overflow.
#[must_use]
pub fn per_slot(context: usize) -> usize {
    context.div_ceil(TOKENS)
}

/// bf16 elements a page holds of every global cache: one page's rows of the
/// global K/V heads at the global head dim (`cuda_pages.zig:13  pub fn
/// pageElems`).
#[must_use]
pub fn page_elems(geo: &Geometry) -> usize {
    TOKENS * geo.global_kv_heads * config::GLOBAL_DIM
}

/// The layers that own a cache: the first ones, before the E-series' shared
/// layers (`cuda_pages.zig:18  pub fn ownLayers`).
#[must_use]
pub fn own_layers(geo: &Geometry, layers: usize) -> usize {
    layers.min(geo.cache_layers())
}

/// Owning layers that are global (`cuda_pages.zig:31  pub fn globalLayers`).
#[must_use]
pub fn global_layers(geo: &Geometry, layers: usize) -> usize {
    (0..own_layers(geo, layers))
        .filter(|&i| config::global(i))
        .count()
}

/// Bytes a page holds across every global owning layer's K and V
/// (`cuda_pages.zig:37  pub fn pageBytes`).
#[must_use]
pub fn page_bytes(geo: &Geometry, layers: usize) -> u64 {
    (global_layers(geo, layers) as u64) * 2 * (page_elems(geo) as u64) * 2
}

/// A sliding layer's ring rows: the window plus the widest prompt chunk
/// (`cuda_forward.zig:96  Model.ringRows`).
#[must_use]
pub fn ring_rows(prompt_most: usize) -> usize {
    config::WINDOW + prompt_most
}

/// The pool layout a paged runner plans: a slot costs its rings and table
/// row, a token its global caches' rows (`cuda_pages.zig:41  pub fn layout`).
/// Labelled adaptation: the cache length and prompt chunk width are explicit
/// arguments instead of reading the unported CUDA `Model`.
#[must_use]
pub fn layout(
    geo: &Geometry,
    layers: usize,
    context: usize,
    prompt_most: usize,
) -> kv_pool::Layout {
    let own = own_layers(geo, layers);
    let mut fixed: u64 = (per_slot(context) as u64) * 4;
    let mut sliding: u64 = 0;
    for i in 0..own {
        if !config::global(i) {
            fixed += 2
                * (ring_rows(prompt_most) as u64)
                * (geo.kv_heads(i) as u64)
                * (config::head_dim(i) as u64)
                * 2;
            sliding += 2 * (geo.kv_heads(i) as u64) * (config::head_dim(i) as u64) * 2;
        }
    }
    let n = global_layers(geo, layers) as u32;
    let mut l = kv_pool::Layout::of_rows(
        Group {
            kind: Kind::Full,
            row: (2 * geo.global_kv_heads * config::GLOBAL_DIM * 2) as u64,
            layers: n,
        },
        TOKENS as u32,
        fixed,
        0,
    );
    l.window = Group::split(Kind::Window, sliding, (own - n as usize) as u32);
    l
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{E4B, UNIFIED12B};

    /// Port-added: the E4B owns 24 caches of 42 (6 global layers), 12B owns
    /// all 48 (8 global), and a page holds 256 rows of the global heads.
    #[test]
    fn page_geometry_follows_the_owning_layers_and_global_head_geometry() {
        assert_eq!(own_layers(&E4B, 42), 24);
        assert_eq!(own_layers(&UNIFIED12B, 48), 48);
        assert_eq!(global_layers(&E4B, 42), 4);
        assert_eq!(global_layers(&UNIFIED12B, 48), 8);
        assert_eq!(E4B.global_kv_heads, 2);
        assert_eq!(page_elems(&E4B), 256 * 2 * config::GLOBAL_DIM);
        assert_eq!(page_elems(&UNIFIED12B), 256 * 512);
        let page = page_bytes(&UNIFIED12B, 48);
        assert_eq!(page / 1024 / 1024, 4);
        assert_eq!(page, 8 * 2 * 256 * 512 * 2);
        assert_eq!(per_slot(4096), 16);
        assert_eq!(per_slot(4097), 17);
        assert_eq!(per_slot(0), 0);
    }

    /// Port-added: the layout charges the rings and page table as fixed bytes
    /// and one row of every global cache as token bytes; the sliding group
    /// splits evenly over the owning sliding layers.
    #[test]
    fn layout_charges_rings_and_tables_as_fixed_and_global_rows_as_tokens() {
        let l = layout(&UNIFIED12B, 6, 4096, 512);
        let table = per_slot(4096) as u64 * 4;
        let ring_row = 2 * 8 * config::SLIDING_DIM as u64 * 2;
        assert_eq!(l.fixed_bytes, table + 5 * ring_row * ring_rows(512) as u64);
        assert_eq!(
            l.token_bytes,
            2 * UNIFIED12B.global_kv_heads as u64 * config::GLOBAL_DIM as u64 * 2
        );
        assert_eq!(l.page_tokens, TOKENS as u32);
        assert_eq!(l.full_layers, 1);
        let window = l.window.unwrap();
        assert_eq!(window.kind, Kind::Window);
        assert_eq!(window.layers, 5);
        assert_eq!(window.row, ring_row);
        assert_eq!(window.bytes(), 5 * ring_row);
        // A model with no global owning layer plans no full group and no
        // sliding window group.
        let none = layout(&UNIFIED12B, 0, 4096, 512);
        assert_eq!(none.token_bytes, 0);
        assert_eq!(none.window, None);
    }
}
