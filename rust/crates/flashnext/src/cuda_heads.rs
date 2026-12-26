//! A layer's head geometry: its DeltaNet key and value heads, attention query
//! and KV heads, and the widths they set.
//!
//! Port of `zig/src/families/flashnext/cuda_heads.zig` (75 lines).

use crate::cuda_prompt_wt::{GDN_DK, GDN_DV, HEAD_DIM, INDEX_DIM, INDEX_HEADS};

/// Upstream: `cuda_heads.zig:7  pub const Heads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    pub nk: u32,
    pub nv: u32,
    pub q: u32,
    pub kv: u32,
}

impl Heads {
    /// The checkpoint's whole layer: what one rank holds today, and the MTP
    /// head always.
    pub const FULL: Heads = Heads {
        nk: 16,
        nv: 48,
        q: 24,
        kv: 2,
    };
    /// One rank's half under the head split.
    pub const HALF: Heads = Heads {
        nk: 8,
        nv: 24,
        q: 12,
        kv: 1,
    };

    #[must_use]
    pub fn eql(a: Heads, b: Heads) -> bool {
        a.nk == b.nk && a.nv == b.nv && a.q == b.q && a.kv == b.kv
    }

    /// The DeltaNet conv channels: q and k of every key head, v of every
    /// value head.
    ///
    /// Upstream: `cuda_heads.zig:30  pub fn convDim`.
    #[must_use]
    pub fn conv_dim(self) -> usize {
        2 * self.nk as usize * GDN_DK + self.nv as usize * GDN_DV
    }

    /// A DeltaNet projection row: the conv channels, then z, b and a.
    ///
    /// Upstream: `cuda_heads.zig:35  pub fn projWidth`.
    #[must_use]
    pub fn proj_width(self) -> usize {
        self.conv_dim() + self.nv as usize * GDN_DV + 2 * self.nv as usize
    }

    /// A DeltaNet output row, the out projection's input.
    ///
    /// Upstream: `cuda_heads.zig:40  pub fn valueDim`.
    #[must_use]
    pub fn value_dim(self) -> usize {
        self.nv as usize * GDN_DV
    }

    /// An attention projection row: each query head's q and gate, k and v of
    /// each KV head, then the whole indexer.
    ///
    /// Upstream: `cuda_heads.zig:45  pub fn projN`.
    #[must_use]
    pub fn proj_n(self) -> usize {
        (2 * self.q as usize + 2 * self.kv as usize) * HEAD_DIM
            + INDEX_HEADS * INDEX_DIM
            + INDEX_DIM
    }

    /// Bytes of one position's keys (or values) in the bf16 attention cache.
    ///
    /// Upstream: `cuda_heads.zig:50  pub fn kvRow`.
    #[must_use]
    pub fn kv_row(self) -> usize {
        self.kv as usize * HEAD_DIM * 2
    }

    /// What each of `world` ranks computes of a layer the head split cuts:
    /// the whole layer at one rank, half at two.
    ///
    /// Upstream: `cuda_heads.zig:55  pub fn split`.
    ///
    /// # Errors
    /// `UnevenHeadSplit` for any world count but 1 or 2.
    pub fn split(world: usize) -> Result<Heads, UnevenHeadSplit> {
        match world {
            1 => Ok(Heads::FULL),
            2 => Ok(Heads::HALF),
            _ => Err(UnevenHeadSplit),
        }
    }
}

/// The head-split refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnevenHeadSplit;

impl std::fmt::Display for UnevenHeadSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnevenHeadSplit")
    }
}

impl std::error::Error for UnevenHeadSplit {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_heads.zig:64  test "the full heads' widths are the checkpoint constants they replace"`.
    #[test]
    fn the_full_heads_widths_are_the_checkpoint_constants_they_replace() {
        let f = Heads::FULL;
        assert_eq!(crate::cuda_prompt_wt::GDN_CONV_DIM, f.conv_dim());
        assert_eq!(crate::cuda_prompt_wt::GDN_PROJ_WIDTH, f.proj_width());
        assert_eq!(crate::cuda_prompt_wt::GDN_VALUE_DIM, f.value_dim());
        assert_eq!(13_952, f.proj_n());
        assert_eq!(f.q as usize * HEAD_DIM, f.value_dim());
        assert_eq!(crate::cuda_prompt_wt::KV_HEADS * HEAD_DIM * 2, f.kv_row());
        assert_eq!(1024, f.kv_row());
    }

    /// Mirrors `cuda_heads.zig:78  test "half the heads: 5,120 conv channels, 8,240-wide DeltaNet rows, 3,072 values, 7,296-wide attention rows"`.
    #[test]
    fn half_the_heads_widths() {
        let h = Heads::HALF;
        assert_eq!(5120, h.conv_dim());
        assert_eq!(8240, h.proj_width());
        assert_eq!(3072, h.value_dim());
        assert_eq!(7296, h.proj_n());
        assert_eq!(512, h.kv_row());
        assert_eq!(
            h.q / h.kv,
            Heads::FULL.q / Heads::FULL.kv
        );
    }

    /// Mirrors `cuda_heads.zig:87  test "one rank holds the whole layer, each of two half of it, and no other world splits"`.
    #[test]
    fn one_rank_holds_the_whole_layer_each_of_two_half_of_it_and_no_other_world_splits() {
        assert!(Heads::eql(Heads::split(1).unwrap(), Heads::FULL));
        assert!(Heads::eql(Heads::split(2).unwrap(), Heads::HALF));
        for w in [0usize, 3, 4] {
            assert_eq!(Err(UnevenHeadSplit), Heads::split(w));
        }
        assert!(!Heads::eql(Heads::HALF, Heads::FULL));
    }
}
