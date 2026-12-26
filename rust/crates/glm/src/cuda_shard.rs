//! A TP rank's share of GLM-5.3 on CUDA (the Python family's ShardPlan):
//! heads one by one, widths in 64s.
//!
//! Port of `zig/src/families/glm/cuda_shard.zig` (163 lines): the `Span`
//! record, the declared `Share` table (`Share.of`, every layer's routed
//! expert rows, `moeMost`, `part`) and its refusals. The declared shares
//! equal the legacy cut (`canon.partition`): every part takes the floor of
//! the block count, the first `remainder` parts take one more.

use crate::config::Config;

/// Elements of an MLP width or the vocabulary a rank takes whole
/// (`cuda_shard.zig:9  pub const unit`).
pub const UNIT: usize = 64;

/// The most ranks a split considers (`shard.max_world` in `mesh`).
pub const MAX_WORLD: usize = 256;

/// A half-open element range [lo, hi) (cuda_shard.zig:12 Span).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub lo: usize,
    pub hi: usize,
}

impl Span {
    /// The range's element count (cuda_shard.zig:16 len).
    pub fn len(self) -> usize {
        self.hi - self.lo
    }

    pub fn is_empty(self) -> bool {
        self.lo >= self.hi
    }
}

/// Why a share refused (cuda_shard.zig's error set).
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

/// The split direction (`mesh.shard.Decl.kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Column,
    Vocab,
}

/// One axis's declaration (`mesh.shard.Decl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decl {
    pub kind: Kind,
    pub unit: usize,
}

/// GLM's shares, declared: heads one by one, widths in 64s (EXL3 experts
/// in 128s), the vocabulary in `head_unit`.
///
/// Upstream: `cuda_shard.zig:93  pub const Decls`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decls {
    pub kda: Decl,
    pub mla: Decl,
    pub dense: Decl,
    pub moe: Decl,
    pub shared: Decl,
    pub vocab: Decl,
}

/// Upstream: `cuda_shard.zig:102  pub fn decls`.
#[must_use]
pub fn decls(c: &Config) -> Decls {
    let u: usize = if c.tfq_align { 128 } else { UNIT };
    Decls {
        kda: Decl {
            kind: Kind::Column,
            unit: 1,
        },
        mla: Decl {
            kind: Kind::Column,
            unit: 1,
        },
        dense: Decl {
            kind: Kind::Column,
            unit: u,
        },
        moe: Decl {
            kind: Kind::Column,
            unit: if c.exl3 || c.tfq_align { 128 } else { UNIT },
        },
        shared: Decl {
            kind: Kind::Column,
            unit: u,
        },
        vocab: Decl {
            kind: Kind::Vocab,
            unit: c.head_unit as usize,
        },
    }
}

/// Rank `rank`'s [lo, hi) of `total` elements under `d`, refused as GLM
/// always has: `BadSplit`, else `EmptyShare`.
///
/// Upstream: `cuda_shard.zig:118  fn span` (over `mesh.shard.range`).
///
/// # Errors
/// [`ShardError::BadSplit`] when `world` is too wide or `total` is not on
/// the unit; [`ShardError::EmptyShare`] when the rank would be left empty.
pub fn span(d: Decl, total: usize, rank: usize, world: usize) -> Result<Span, ShardError> {
    if world > MAX_WORLD {
        return Err(ShardError::BadSplit);
    }
    if d.unit == 0 || total % d.unit != 0 {
        return Err(ShardError::BadSplit);
    }
    let blocks = total / d.unit;
    let q = blocks / world;
    let rem = blocks % world;
    let len = q + usize::from(rank < rem);
    if len == 0 {
        return Err(ShardError::EmptyShare);
    }
    let start = rank * q + rank.min(rem);
    Ok(Span {
        lo: start * d.unit,
        hi: (start + len) * d.unit,
    })
}

/// A TP rank's share of every axis of a checkpoint.
///
/// Upstream: `cuda_shard.zig:20  pub const Share`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub rank: usize,
    pub world: usize,
    pub kda: Span,
    pub mla: Span,
    pub dense: Span,
    pub moe: Span,
    pub shared: Span,
    pub vocab: Span,
}

impl Share {
    /// Rank `rank` of `world`; refused where a rank would be left empty.
    ///
    /// Upstream: `cuda_shard.zig:31  pub fn of`.
    ///
    /// # Errors
    /// [`ShardError::BadRank`], [`ShardError::BadSplit`] or
    /// [`ShardError::EmptyShare`].
    pub fn of(c: &Config, rank: usize, world: usize) -> Result<Share, ShardError> {
        if world == 0 || rank >= world {
            return Err(ShardError::BadRank);
        }
        let d = decls(c);
        Ok(Share {
            rank,
            world,
            // full GLM-5.3 has no KDA heads
            kda: if c.kda_heads == 0 {
                Span { lo: 0, hi: 0 }
            } else {
                span(d.kda, c.kda_heads as usize, rank, world)?
            },
            mla: span(d.mla, c.mla_heads as usize, rank, world)?,
            dense: span(d.dense, c.dense_inter as usize, rank, world)?,
            moe: span(d.moe, c.moe_inter as usize, rank, world)?,
            shared: span(d.shared, c.shared_inter as usize, rank, world)?,
            vocab: span(d.vocab, c.vocab as usize, rank, world)?,
        })
    }

    /// Layer `i`'s routed expert rows: full GLM-5.3's ranks take the cut's
    /// larger parts in turn, a layer each.
    ///
    /// Upstream: `cuda_shard.zig:58  pub fn moeAt`.
    ///
    /// # Errors
    /// As [`span`] (only for a non-DSA config's own share, which is
    /// already fixed).
    pub fn moe_at(self, c: &Config, i: usize) -> Result<Span, ShardError> {
        if !c.dsa {
            return Ok(self.moe);
        }
        span(
            decls(c).moe,
            c.moe_inter as usize,
            (self.rank + i) % self.world,
            self.world,
        )
    }

    /// The most routed expert rows a layer gives this rank (its buffers'
    /// width).
    ///
    /// Upstream: `cuda_shard.zig:63  pub fn moeMost`.
    #[must_use]
    pub fn moe_most(self, c: &Config) -> usize {
        let mut most = self.moe.len();
        if c.dsa {
            for p in 0..self.world {
                most = most.max(
                    span(decls(c).moe, c.moe_inter as usize, p, self.world)
                        .unwrap_or(self.moe)
                        .len(),
                );
            }
        }
        most
    }

    /// This rank's routed expert rows over the MoE layers as (part, whole).
    ///
    /// Upstream: `cuda_shard.zig:74  fn moeRows`.
    #[must_use]
    pub fn moe_rows(self, c: &Config) -> [u64; 2] {
        if !c.dsa || c.layers + c.mtp <= c.dense_layers {
            return [self.moe.len() as u64, u64::from(c.moe_inter)];
        }
        let mut sum: u64 = 0;
        for i in (c.dense_layers as usize)..((c.layers + c.mtp) as usize) {
            sum += self.moe_at(c, i).unwrap_or(self.moe).len() as u64;
        }
        [
            sum,
            u64::from(c.layers + c.mtp - c.dense_layers) * u64::from(c.moe_inter),
        ]
    }

    /// This rank's largest fraction of an axis as (part, whole): its
    /// weights are at most that much of the checkpoint.
    ///
    /// Upstream: `cuda_shard.zig:84  pub fn part`.
    #[must_use]
    pub fn part(self, c: &Config) -> [u64; 2] {
        let axes = [
            [self.kda.len() as u64, u64::from(c.kda_heads)],
            [self.mla.len() as u64, u64::from(c.mla_heads)],
            [self.dense.len() as u64, u64::from(c.dense_inter)],
            self.moe_rows(c),
            [self.shared.len() as u64, u64::from(c.shared_inter)],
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the declared shares against the legacy partition
    /// (the zig file's `the declared shares equal the cut before them at
    /// every world to 16, refusals and their order included`).
    #[test]
    fn the_declared_shares_equal_the_legacy_partition_at_every_world_to_16() {
        let c = Config::default();
        for world in 1..17usize {
            for rank in 0..world {
                let s = Share::of(&c, rank, world).unwrap();
                let block = 64usize / world;
                let rem = 64 % world;
                let len = block + usize::from(rank < rem);
                let start = rank * block + rank.min(rem);
                if len == 0 {
                    continue;
                }
                assert_eq!(s.mla, Span { lo: start, hi: start + len });
                assert_eq!(s.kda, s.mla);
                let dblock = 192usize / world;
                let drem = 192 % world;
                let dlen = dblock + usize::from(rank < drem);
                let dstart = rank * dblock + rank.min(drem);
                assert_eq!(s.dense, Span { lo: dstart * 64, hi: (dstart + dlen) * 64 });
            }
        }
        assert_eq!(Share::of(&c, 2, 2), Err(ShardError::BadRank));
        let mut exl3 = Config {
            exl3: true,
            head_unit: 128,
            ..Config::default()
        };
        assert_eq!(
            Share::of(&exl3, 0, 4).unwrap().vocab,
            Span { lo: 0, hi: 38784 }
        );
        exl3.vocab = 200;
        assert_eq!(Share::of(&exl3, 0, 3), Err(ShardError::BadSplit));
        let flash = Config {
            kda_heads: 1,
            ..Config::default()
        };
        assert_eq!(Share::of(&flash, 1, 2), Err(ShardError::EmptyShare));
    }
}
