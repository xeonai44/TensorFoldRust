//! A TP rank's share of MiniMax-M3.1-Flash: whole key heads, widths in 128s
//! (EXL3 tiles and rotations).
//!
//! Port of `zig/src/families/minimax_m3/cuda_shard.zig` (89 lines); the host
//! split arithmetic only (the CUDA family/upload remains device-bound).

use crate::config::Config;

/// Elements of an MLP width or the vocabulary a rank takes whole.
///
/// Upstream: `cuda_shard.zig:7  pub const unit`.
pub const UNIT: usize = 128;

/// A rank's half-open slice of one axis.
///
/// Upstream: `cuda_shard.zig:9  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub lo: usize,
    pub hi: usize,
}

impl Span {
    /// Upstream: `cuda_shard.zig:13  pub fn len`.
    #[must_use]
    pub fn len(self) -> usize {
        self.hi - self.lo
    }

    /// Whether the rank's slice holds no elements.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.hi <= self.lo
    }
}

/// The shard refusals (`cuda_shard.zig:29`, `:66`, `:68`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardError {
    BadRank,
    BadSplit,
    EmptyShare,
}

impl std::fmt::Display for ShardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ShardError::BadRank => "BadRank",
            ShardError::BadSplit => "BadSplit",
            ShardError::EmptyShare => "EmptyShare",
        })
    }
}

impl std::error::Error for ShardError {}

/// One rank's slices of every axis.
///
/// Upstream: `cuda_shard.zig:18  pub const Share`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub rank: usize,
    pub world: usize,
    /// Key heads; a key head's query heads (`heads / kv_heads` of them) and
    /// its index head come with it.
    pub kv: Span,
    /// The dense MLP's intermediate rows.
    pub dense: Span,
    /// Each routed expert's intermediate rows.
    pub moe: Span,
    /// The shared expert's intermediate rows.
    pub shared: Span,
    /// The head's rows.
    pub vocab: Span,
}

impl Share {
    /// Rank `rank` of `world`; refused where a rank would be left empty or a
    /// cut would split a head or a 128-block.
    ///
    /// Upstream: `cuda_shard.zig:28  pub fn of`.
    ///
    /// # Errors
    /// [`ShardError::BadRank`] for a bad world/rank, [`ShardError::BadSplit`]
    /// for an axis not a whole unit, [`ShardError::EmptyShare`] when a rank
    /// would be empty.
    pub fn of(c: &Config, rank: usize, world: usize) -> Result<Share, ShardError> {
        if world == 0 || rank >= world {
            return Err(ShardError::BadRank);
        }
        Ok(Share {
            rank,
            world,
            kv: span(c.kv_heads as usize, 1, rank, world)?,
            dense: span(c.dense_intermediate as usize, UNIT, rank, world)?,
            moe: span(c.moe_intermediate as usize, UNIT, rank, world)?,
            shared: span(c.shared_intermediate as usize, UNIT, rank, world)?,
            vocab: span(c.vocab as usize, UNIT, rank, world)?,
        })
    }

    /// This rank's query heads: the groups of its key heads.
    ///
    /// Upstream: `cuda_shard.zig:42  pub fn queries`.
    #[must_use]
    pub fn queries(&self, c: &Config) -> Span {
        let g = (c.heads / c.kv_heads) as usize;
        Span {
            lo: self.kv.lo * g,
            hi: self.kv.hi * g,
        }
    }

    /// This rank's largest fraction of an axis as `(part, whole)`: its weights
    /// are at most that much of the checkpoint.
    ///
    /// Upstream: `cuda_shard.zig:48  pub fn part`.
    #[must_use]
    pub fn part(&self, c: &Config) -> [u64; 2] {
        let axes: [[u64; 2]; 5] = [
            [self.kv.len() as u64, u64::from(c.kv_heads)],
            [self.dense.len() as u64, u64::from(c.dense_intermediate)],
            [self.moe.len() as u64, u64::from(c.moe_intermediate)],
            [self.shared.len() as u64, u64::from(c.shared_intermediate)],
            [self.vocab.len() as u64, u64::from(c.vocab)],
        ];
        let mut best: [u64; 2] = [0, 1];
        for x in axes {
            if x[0] * best[1] > best[0] * x[1] {
                best = x;
            }
        }
        best
    }
}

/// Rank `rank`'s `[lo, hi)` of `total` elements taken in whole `per`s, the
/// first ranks one more when uneven.
///
/// Upstream: `cuda_shard.zig:65  fn span`.
fn span(total: usize, per: usize, rank: usize, world: usize) -> Result<Span, ShardError> {
    if total % per != 0 {
        return Err(ShardError::BadSplit);
    }
    let units = total / per;
    if units < world {
        return Err(ShardError::EmptyShare);
    }
    let base = units / world;
    let extra = units % world;
    let lo = rank * base + rank.min(extra);
    let hi = lo + base + usize::from(rank < extra);
    Ok(Span {
        lo: lo * per,
        hi: hi * per,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_shard.zig:76`: TP=2 halves every axis of the release's
    /// shape (the vocabulary in 128s); TP=4 takes a key head each; TP=5 is
    /// refused.
    #[test]
    fn tp2_halves_every_axis_tp4_takes_a_key_head_each_and_tp5_is_refused() {
        let c = Config::default();
        let r1 = Share::of(&c, 1, 2).unwrap();
        assert_eq!(Span { lo: 2, hi: 4 }, r1.kv);
        assert_eq!(Span { lo: 32, hi: 64 }, r1.queries(&c));
        assert_eq!(Span { lo: 6144, hi: 12288 }, r1.dense);
        assert_eq!(Span { lo: 1536, hi: 3072 }, r1.moe);
        // 1563 blocks of 128: 782 and 781
        assert_eq!(Span { lo: 100096, hi: 200064 }, r1.vocab);
        assert_eq!(Span { lo: 3, hi: 4 }, Share::of(&c, 3, 4).unwrap().kv);
        assert_eq!(Err(ShardError::EmptyShare), Share::of(&c, 0, 5));
        assert_eq!(Err(ShardError::BadRank), Share::of(&c, 2, 2));
        // rank 0's largest fraction is its 782 of the vocabulary's 1563 blocks
        assert_eq!(
            [100096u64, 200064],
            Share::of(&c, 0, 2).unwrap().part(&c)
        );
    }
}
