//! A stream's state on a HIP rank: host layout arithmetic for the sparse
//! layers' keys, DeltaNet states and the n-gram tail.
//!
//! Port of the host half of `zig/src/families/flashnext/hip/cache.zig`:
//! `max_window`, `SparseView`, `LinearView`, `Layout` and its two tests. The
//! device `Caches`/`Pool` allocations stay on the HIP engine.

use crate::hip_model::{Act, Dims};

/// Most rows a verified window holds: the pending token and up to seven
/// drafts (copies use the width; MTP drafts 3).
///
/// Upstream: `cache.zig:9  pub const max_window`.
pub const MAX_WINDOW: usize = 8;

/// Where the bytes of one sparse layer's caches start, and their strides.
///
/// Upstream: `cache.zig:12  pub const SparseView`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseView {
    pub k: u64,
    pub v: u64,
    pub raw: u64,
    pub pooled: u64,
}

/// Where one DeltaNet layer's conv tail (fp32 (taps - 1, channels)) and
/// recurrent state (fp32) live.
///
/// Upstream: `cache.zig:15  pub const LinearView`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearView {
    pub conv: u64,
    pub state: u64,
}

/// Upstream: `cache.zig:17  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub sparse: usize,
    pub linear: usize,
    pub act: usize,
    pub cap: usize,
    pub kv_bytes: usize,
    pub raw_bytes: usize,
    pub pooled_bytes: usize,
    pub conv_bytes: usize,
    pub state_bytes: usize,
    pub tail_rows: usize,
    pub tail_bytes: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_dim: usize,
    pub ratio: usize,
}

impl Layout {
    /// Upstream: `cache.zig:34  pub fn of`.
    #[must_use]
    pub fn of(d: Dims, kinds: &[bool], cap: usize, act: Act) -> Layout {
        let mut sparse = 0usize;
        for &linear in kinds {
            if !linear {
                sparse += 1;
            }
        }
        let a = act.size();
        let blocks = cap / d.index_ratio + 1;
        let wide = d.wide();
        Layout {
            sparse,
            linear: kinds.len() - sparse,
            act: a,
            cap,
            kv_bytes: d.kv_heads * cap * d.head_dim * a,
            raw_bytes: cap * d.index_dim * a,
            pooled_bytes: blocks * d.index_dim * a,
            conv_bytes: (d.conv - 1) * d.conv_width() * 4,
            state_bytes: d.value_heads * d.key_dim * d.value_dim * 4,
            tail_rows: d.ngram * (d.ple_taps - 1),
            tail_bytes: d.ngram * (d.ple_taps - 1) * wide * a,
            kv_heads: d.kv_heads,
            head_dim: d.head_dim,
            index_dim: d.index_dim,
            ratio: d.index_ratio,
        }
    }

    fn sparse_bytes(&self) -> usize {
        2 * self.kv_bytes + self.raw_bytes + self.pooled_bytes
    }

    fn linear_bytes(&self) -> usize {
        self.conv_bytes + self.state_bytes
    }

    /// Device bytes of the caches past the sparse layers (linear, then the
    /// n-gram tail); also a side buffer's size.
    ///
    /// Upstream: `cache.zig:67  pub fn restBytes`.
    #[must_use]
    pub fn rest_bytes(&self) -> usize {
        self.linear * self.linear_bytes() + self.tail_bytes
    }

    /// Device bytes of a stream's caches at `cap` positions.
    ///
    /// Upstream: `cache.zig:72  pub fn bytes`.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.sparse * self.sparse_bytes() + self.linear * self.linear_bytes() + self.tail_bytes
    }

    /// Bytes of the state after `at` positions: the sparse layers' first
    /// `at` rows, the rest whole.
    ///
    /// Upstream: `cache.zig:77  pub fn stateBytes`.
    #[must_use]
    pub fn state_bytes(&self, at: usize) -> usize {
        let sparse_rows = 2 * self.kv_heads * at * self.head_dim * self.act
            + at * self.index_dim * self.act
            + at / self.ratio * self.index_dim * self.act;
        self.sparse * sparse_rows + self.linear * self.linear_bytes() + self.tail_bytes
    }

    /// Device bytes of a window's snapshots: every DeltaNet layer's conv
    /// tail and state after each row.
    ///
    /// Upstream: `cache.zig:84  pub fn windowBytes`.
    #[must_use]
    pub fn window_bytes(&self) -> usize {
        MAX_WINDOW * self.linear * self.linear_bytes()
    }

    /// Device bytes of the n-gram conv's input over a window: the tail, then
    /// the window's rows.
    ///
    /// Upstream: `cache.zig:89  pub fn cinBytes`.
    #[must_use]
    pub fn cin_bytes(&self) -> usize {
        self.tail_bytes + MAX_WINDOW * (self.tail_bytes / self.tail_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    fn tp4_layout() -> Layout {
        let c = config::parse(FIXTURE).unwrap();
        let d = Dims::of(&c, 4).unwrap();
        let kinds = Dims::linear_kinds(&c).unwrap();
        Layout::of(d, &kinds, 4096, Act::F16)
    }

    /// Mirrors `cache.zig:269  test "a stream's bytes at tp 4: 12 sparse layers' caches, 36 DeltaNet states and the n-gram tail"`.
    #[test]
    fn stream_bytes_at_tp4() {
        let l = tp4_layout();
        assert_eq!(l.sparse, 12);
        assert_eq!(l.linear, 36);
        let per_layer = 2 * 4096 * 256 * 2 + 4096 * 128 * 2 + 1025 * 128 * 2;
        let linear = 3 * 2560 * 4 + 12 * 128 * 128 * 4;
        assert_eq!(l.bytes(), 12 * per_layer + 36 * linear + 9 * 10240 * 2);
    }

    /// Mirrors `cache.zig:284  test "a window's snapshots hold eight rows at tp 4: the pending token and seven copied or drafted ones"`.
    #[test]
    fn window_snapshots_hold_eight_rows_at_tp4() {
        let l = tp4_layout();
        let linear = 3 * 2560 * 4 + 12 * 128 * 128 * 4;
        assert_eq!(l.window_bytes(), 8 * 36 * linear);
        assert_eq!(l.cin_bytes(), l.tail_bytes + 8 * (l.tail_bytes / l.tail_rows));
    }
}
