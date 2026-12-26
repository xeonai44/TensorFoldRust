//! A FlashNext layer's head geometry: its DeltaNet key and value heads,
//! attention query and KV heads, and the widths they set.
//!
//! Port of the host geometry half of
//! `zig/src/families/flashnext/cuda_heads.zig` (90 lines).

use crate::shape::FLASHNEXT_125B;

/// `cuda_gdn.dk` / `cuda_gdn.dv` for the compiled FlashNext geometry.
///
/// Upstream: `cuda_gdn.zig:8  pub const dk` and `:9  pub const dv`.
pub const GDN_DK: usize = 128;
pub const GDN_DV: usize = 128;
/// `cuda_prompt_wt.head_dim`.
///
/// Upstream: `cuda_prompt_wt.zig:23  pub const head_dim`.
pub const HEAD_DIM: usize = FLASHNEXT_125B.head_dim;
/// `cuda_prompt_wt.index_heads` / `index_dim`.
///
/// Upstream: `cuda_prompt_wt.zig:33  pub const index_heads` and `:34  pub const index_dim`.
pub const INDEX_HEADS: usize = FLASHNEXT_125B.index_heads;
pub const INDEX_DIM: usize = FLASHNEXT_125B.index_dim;

/// A layer's head counts.
///
/// Upstream: `cuda_heads.zig:7  pub const Heads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    pub nk: u32,
    pub nv: u32,
    pub q: u32,
    pub kv: u32,
}

/// Why a head split refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadSplitError {
    UnevenHeadSplit,
}

impl std::fmt::Display for HeadSplitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnevenHeadSplit")
    }
}

impl std::error::Error for HeadSplitError {}

impl Heads {
    /// The checkpoint's whole layer: what one rank holds today, and the MTP
    /// head always.
    ///
    /// Upstream: `cuda_heads.zig:14  pub const full`.
    pub const FULL: Heads = Heads {
        nk: 16,
        nv: 48,
        q: 24,
        kv: 2,
    };
    /// One rank's half under the head split: key and value heads halved (1:3
    /// kept), one KV head and its 12 queries.
    ///
    /// Upstream: `cuda_heads.zig:16  pub const half`.
    pub const HALF: Heads = Heads {
        nk: 8,
        nv: 24,
        q: 12,
        kv: 1,
    };

    /// Upstream: `cuda_heads.zig:18  pub fn eql`.
    #[must_use]
    pub fn eql(self, other: Heads) -> bool {
        self.nk == other.nk && self.nv == other.nv && self.q == other.q && self.kv == other.kv
    }

    /// The DeltaNet conv channels: q and k of every key head, v of every
    /// value head.
    ///
    /// Upstream: `cuda_heads.zig:23  pub fn convDim`.
    #[must_use]
    pub fn conv_dim(self) -> usize {
        2 * self.nk as usize * GDN_DK + self.nv as usize * GDN_DV
    }

    /// A DeltaNet projection row: the conv channels, then z, b and a.
    ///
    /// Upstream: `cuda_heads.zig:28  pub fn projWidth`.
    #[must_use]
    pub fn proj_width(self) -> usize {
        self.conv_dim() + self.nv as usize * GDN_DV + 2 * self.nv as usize
    }

    /// A DeltaNet output row, the out projection's input (an attention row's
    /// q * head_dim is the same width).
    ///
    /// Upstream: `cuda_heads.zig:33  pub fn valueDim`.
    #[must_use]
    pub fn value_dim(self) -> usize {
        self.nv as usize * GDN_DV
    }

    /// An attention projection row: each query head's q and gate, k and v of
    /// each KV head, then the whole indexer.
    ///
    /// Upstream: `cuda_heads.zig:38  pub fn projN`.
    #[must_use]
    pub fn proj_n(self) -> usize {
        (2 * self.q as usize + 2 * self.kv as usize) * HEAD_DIM
            + INDEX_HEADS * INDEX_DIM
            + INDEX_DIM
    }

    /// Bytes of one position's keys (or values) in the bf16 attention cache.
    ///
    /// Upstream: `cuda_heads.zig:43  pub fn kvRow`.
    #[must_use]
    pub fn kv_row(self) -> usize {
        self.kv as usize * HEAD_DIM * 2
    }

    /// What each of `world` ranks computes of a layer the head split cuts:
    /// the whole layer at one rank, half at two.
    ///
    /// Upstream: `cuda_heads.zig:48  pub fn split`.
    ///
    /// # Errors
    /// [`HeadSplitError::UnevenHeadSplit`] for any world other than 1 or 2.
    pub fn split(world: usize) -> Result<Heads, HeadSplitError> {
        match world {
            1 => Ok(Heads::FULL),
            2 => Ok(Heads::HALF),
            _ => Err(HeadSplitError::UnevenHeadSplit),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_heads.zig:65  test "the full heads' widths are the checkpoint constants they replace"`.
    #[test]
    fn the_full_heads_widths_are_the_checkpoint_constants_they_replace() {
        let f = Heads::FULL;
        assert_eq!(10240, f.conv_dim());
        assert_eq!(16480, f.proj_width());
        assert_eq!(6144, f.value_dim());
        assert_eq!(13952, f.proj_n());
        assert_eq!(6144, f.q as usize * HEAD_DIM);
        assert_eq!(FLASHNEXT_125B.kv_heads * HEAD_DIM * 2, f.kv_row());
        assert_eq!(1024, f.kv_row());
    }

    /// Mirrors `cuda_heads.zig:76  test "half the heads: 5,120 conv channels, 8,240-wide DeltaNet rows, 3,072 values, 7,296-wide attention rows"`.
    #[test]
    fn half_the_heads_have_half_the_conv_and_attention_rows() {
        let h = Heads::HALF;
        assert_eq!(5120, h.conv_dim());
        assert_eq!(8240, h.proj_width());
        assert_eq!(3072, h.value_dim());
        assert_eq!(7296, h.proj_n());
        assert_eq!(512, h.kv_row());
        assert_eq!(h.q / h.kv, Heads::FULL.q / Heads::FULL.kv);
    }

    /// Mirrors `cuda_heads.zig:86  test "one rank holds the whole layer, each of two half of it, and no other world splits"`.
    #[test]
    fn one_rank_holds_the_whole_layer_each_of_two_half_of_it_and_no_other_world_splits() {
        assert!(Heads::split(1).unwrap().eql(Heads::FULL));
        assert!(Heads::split(2).unwrap().eql(Heads::HALF));
        for w in [0usize, 3, 4] {
            assert_eq!(Heads::split(w), Err(HeadSplitError::UnevenHeadSplit));
        }
        assert!(!Heads::HALF.eql(Heads::FULL));
    }
}
