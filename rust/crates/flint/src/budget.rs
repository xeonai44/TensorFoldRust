//! What a Flint load may hold: core's load budget over Flint's caches.
//!
//! Port of `zig/src/families/flint/budget.zig` (15 lines).

use tensorfold_core::load_budget;

use crate::config::Config;
use crate::state;

pub use load_budget::caches;

/// The longest context one stream's caches fit in `bytes`, at most `most`.
///
/// Upstream: `budget.zig:9  pub fn longest`.
#[must_use]
pub fn longest(c: &Config, bytes: u64, most: usize) -> usize {
    load_budget::longest(c, state::cache_bytes, bytes, most)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the longest context grows with the budget and refuses too little room.
    #[test]
    fn port_added_longest_context_grows_with_the_budget() {
        let c = crate::config::parse(include_str!("../fixtures/config_fixture.json")).unwrap();
        let small = longest(&c, state::cache_bytes(&c, 4096) as u64, 1 << 20);
        assert!(small >= 4096);
        let big = longest(&c, state::cache_bytes(&c, 16384) as u64, 1 << 20);
        assert!(big >= 16384 && big > small);
        assert_eq!(longest(&c, 0, 1 << 20), 0);
        // caches() re-exported from core agrees with the core formula
        let gib = 1u64 << 30;
        assert_eq!(
            caches(256 * gib, 240 * gib, None, 24 * gib),
            Ok(192 * gib - 24 * gib - load_budget::MARGIN)
        );
    }
}
