//! What a Step-5 load may hold: core's load budget over Step-5's caches.
//!
//! Port of `zig/src/families/step5/budget.zig` (15 lines).

use crate::config::Config;
use crate::snapshot::cache_bytes;
use tensorfold_core::load_budget;

/// Upstream: `budget.zig:6  pub const caches`.
pub use tensorfold_core::load_budget::caches;

/// The longest context one stream's caches fit in `bytes`, at most `most`.
/// Upstream: `budget.zig:9  pub fn longest`.
#[must_use]
pub fn longest(c: &Config, bytes: u64, most: usize) -> usize {
    load_budget::longest(c, cache_bytes, bytes, most)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `budget.zig:13  test { _ = load; }` (`port-added` runtime check
    /// that the budget delegates to core's cache_bytes walk).
    #[test]
    fn the_budget_loads_core_load_budget_over_step5_caches() {
        let c = crate::config::parse(crate::config::FIXTURE).unwrap();
        let one = cache_bytes(&c, 1) as u64;
        assert_eq!(longest(&c, one.saturating_sub(1), 4096), 0);
        let fit = longest(&c, one, 4096);
        assert!((1..=4096).contains(&fit));
        assert!(cache_bytes(&c, fit) as u64 <= one);
        let _ = caches(256 << 30, 240 << 30, None, 24 << 30).unwrap();
        let _ = load_budget::MARGIN;
    }
}
