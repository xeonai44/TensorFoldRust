//! Host sizing for paged and grow-as-used K/V slots.
//!
//! Port of the host-testable formulas of `zig/src/families/qwen27/kv_pages.zig`
//! (84 lines) and `kv_slots.zig` (167 lines): the paged layout arithmetic and
//! slot row accounting. `Pages`, buffers, residency and blit swaps stay
//! device-bound gaps; `kv_grow` and `slot_pages` already carry their host
//! halves.

use tensorfold_core::kv_pool::Layout;
use tensorfold_core::metal_kv_pages::PAGE_TOKENS;

use crate::config::Config;

/// The paged K/V layout: each attention layer's keys then values, 256 rows a
/// page (kv_pages.zig:14 `pagedLayout`).
///
/// Upstream: `kv_pages.zig:14  pub fn pagedLayout`.
#[must_use]
pub fn paged_layout(c: &Config, attention_layers: usize) -> Layout {
    Layout {
        fixed_bytes: 0,
        token_bytes: (attention_layers * 2 * c.kv_dim() * 2) as u64,
        page_tokens: PAGE_TOKENS as u32,
        snap_bytes: 0,
        ..Layout::default()
    }
}

/// One slot's K/V rows across the attention layers (kv_slots.zig:122
/// `slotBytes`).
///
/// Upstream: `kv_slots.zig:122  pub fn slotBytes`.
#[must_use]
pub fn slot_bytes(layers: usize, capacity: u32, kv_dim: usize) -> usize {
    layers * 2 * capacity as usize * kv_dim * 2
}

/// The K/V rows a slot holds now: the fewest any attention layer holds
/// (kv_slots.zig:145 `heldRows`).
///
/// Upstream: `kv_slots.zig:145  pub fn heldRows`.
#[must_use]
pub fn held_rows(capacities: &[u32]) -> u32 {
    capacities.iter().copied().min().unwrap_or(u32::MAX)
}

/// Whether a release/refit request must give the slot new buffers: `held` is
/// the widest layer's capacity, `slot_rows` the fewest (kv_slots.zig:84
/// `refit`).
///
/// Upstream: `kv_slots.zig:84  pub fn refit` (guard).
#[must_use]
pub fn needs_refit(held: u32, slot_rows: u32, first: u32) -> bool {
    !(held == first && slot_rows == first)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the paged layout scales with attention layers and the
    /// slot accounting matches `kv_slots.zig:122,145`.
    #[test]
    fn port_added_paged_layout_and_slot_accounting() {
        let c = Config::default();
        let l = paged_layout(&c, 16);
        assert_eq!(0, l.fixed_bytes);
        assert_eq!(256, l.page_tokens);
        assert_eq!(0, l.snap_bytes);
        assert_eq!((16 * 2 * c.kv_dim() * 2) as u64, l.token_bytes);
        assert_eq!(1, l.pages(1));
        assert_eq!(1, l.pages(256));
        assert_eq!(2, l.pages(257));
        assert_eq!(16 * 2 * 512 * c.kv_dim() * 2, slot_bytes(16, 512, c.kv_dim()));
        assert_eq!(4, held_rows(&[8, 4, 6]));
        assert_eq!(u32::MAX, held_rows(&[]));
        assert!(!needs_refit(16, 16, 16));
        assert!(needs_refit(16, 8, 16));
        assert!(needs_refit(16, 16, 8));
    }
}
