//! Bytes of a stream's state and of the prompt cache: pages of keys and
//! values, and the linear layers' state.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/engine/memory.zig` (36
//! lines). Upstream has no walks; the port adds one geometry test.

use crate::spec::Spec;

/// Positions in one pool page (`forward/pages.zig: tokens`).
pub const PAGE_TOKENS: usize = 64;

/// Bytes of one page of the pool: the keys and values of 64 positions in
/// every attention layer.
///
/// Upstream: `engine/memory.zig:7  pub fn pageBytes`.
#[must_use]
pub fn page_bytes(s: &Spec, act_bytes: usize) -> usize {
    let mut full = 0usize;
    for i in 0..s.n_layers {
        if s.full(i) {
            full += 1;
        }
    }
    full * 2 * s.kv_heads * s.head_dim * act_bytes * PAGE_TOKENS
}

/// One stream's (or one snapshot's) linear state: the conv window and the
/// recurrent state of every linear layer.
///
/// Upstream: `engine/memory.zig:14  pub fn linearBytes`.
#[must_use]
pub fn linear_bytes(s: &Spec) -> usize {
    let mut full = 0usize;
    for i in 0..s.n_layers {
        if s.full(i) {
            full += 1;
        }
    }
    let conv = (s.key_width() * 2 + s.value_width()) * (s.conv - 1) * 4;
    let recurrent = s.value_heads * s.value_dim * s.key_dim * 4;
    (s.n_layers - full) * (conv + recurrent)
}

/// Bytes one stream's caches hold at `tokens` positions: attention keys and
/// values plus the linear layers' state.
///
/// Upstream: `engine/memory.zig:23  pub fn stateBytes`.
#[must_use]
pub fn state_bytes(s: &Spec, act_bytes: usize, tokens: usize) -> usize {
    let mut full = 0usize;
    for i in 0..s.n_layers {
        if s.full(i) {
            full += 1;
        }
    }
    full * 2 * s.kv_heads * s.head_dim * act_bytes * tokens + linear_bytes(s)
}

/// What `budget` bytes of prompt cache hold: at most `slots` snapshots, up to
/// half of it, and pages for the rest.
///
/// Upstream: `engine/memory.zig:30  pub const Cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cache {
    pub pages: usize,
    pub snaps: usize,
}

/// Upstream: `engine/memory.zig:32  pub fn cache`.
#[must_use]
pub fn cache(s: &Spec, act_bytes: usize, budget: usize, slots: usize) -> Cache {
    let snap = linear_bytes(s).max(1);
    let snaps = slots.min(budget / 2 / snap);
    Cache {
        pages: (budget - snaps * snap) / page_bytes(s, act_bytes).max(1),
        snaps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the geometry menu keeps each layer kind's own bytes and
    /// shares a budget between snapshots and pages.
    #[test]
    fn geometry_counts_attention_and_linear_layers() {
        let mut s = Spec::sample();
        s.n_layers = 4;
        s.full_layers = [false; crate::spec::MAX_LAYERS];
        s.full_layers[0] = true;
        s.full_layers[2] = true;
        let act = 2;
        let page = page_bytes(&s, act);
        assert_eq!(page, 2 * 2 * s.kv_heads * s.head_dim * act * 64);
        let linear = linear_bytes(&s);
        let conv = (s.key_width() * 2 + s.value_width()) * (s.conv - 1) * 4;
        let recurrent = s.value_heads * s.value_dim * s.key_dim * 4;
        assert_eq!(linear, 2 * (conv + recurrent));
        assert_eq!(state_bytes(&s, act, 128), 2 * page + linear);
        let budget = linear * 8 + page * 4;
        let got = cache(&s, act, budget, 4);
        assert_eq!(got.snaps, 4);
        assert_eq!(got.pages, (budget - 4 * linear) / page);
        let capped = cache(&s, act, budget, 2);
        assert_eq!(capped.snaps, 2);
        assert!(capped.pages > got.pages);
        assert_eq!(cache(&s, act, 0, 4), Cache { pages: 0, snaps: 0 });
    }
}
