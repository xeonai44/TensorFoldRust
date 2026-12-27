//! Nemotron-H on a HIP rank: the checkpoint's dimensions and this rank's
//! share of what tensor parallelism splits.
//!
//! Host subset of `zig/src/families/nemotron/hip/model.zig` (`Kind`'s size,
//! `Dims`, `Dims.of`, `Dims.whole`) and its host test. Device weights and
//! per-mixer structs remain on the HIP engine.

use crate::config::Config;

/// The activation dtype the HIP ops number (`zig/src/hip/ops/types.zig:6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    F32,
    F16,
    Bf16,
}

impl Act {
    /// Upstream: `ops/types.zig:12  Kind.size`.
    #[must_use]
    pub fn size(self) -> usize {
        if self == Act::F32 {
            4
        } else {
            2
        }
    }
}

/// Why the rank split failed (`model.zig:59  error{UnevenSplit}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnevenSplit {
    UnevenSplit,
}

impl std::fmt::Display for UnevenSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnevenSplit")
    }
}

impl std::error::Error for UnevenSplit {}

/// The checkpoint's dimensions, and this rank's share of what tensor
/// parallelism splits (`model.zig:11  pub const Dims`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dims {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    pub world: usize,
    pub rank: usize,
    /// This rank's query heads and the kv heads they read.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// This rank's Mamba heads and groups.
    pub mamba_heads: usize,
    pub mamba_head_dim: usize,
    pub groups: usize,
    pub state: usize,
    pub conv_kernel: usize,
    pub dt_min: f32,
    pub dt_max: f32,
    /// Every routed expert (the router scores them all), and this rank's run
    /// of them from `first_expert`.
    pub experts: usize,
    pub rank_experts: usize,
    pub first_expert: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub routed_scaling: f32,
    pub norm_topk: bool,
    /// This rank's rows of the vocabulary head.
    pub vocab_rows: usize,
}

impl Dims {
    /// Upstream: `model.zig:44  pub fn inner`.
    #[must_use]
    pub fn inner(&self) -> usize {
        self.mamba_heads * self.mamba_head_dim
    }

    /// The conv's channels on this rank: x, then B and C
    /// (`model.zig:49  pub fn convDim`).
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    /// in_proj's rows on this rank: z, x, B, C, dt (`model.zig:54  pub fn projDim`).
    #[must_use]
    pub fn proj_dim(&self) -> usize {
        self.inner() + self.conv_dim() + self.mamba_heads
    }

    /// Upstream: `model.zig:59  pub fn of`.
    ///
    /// # Errors
    /// [`UnevenSplit`] when a split dimension does not divide over `world`.
    pub fn of(c: &Config, world: usize, rank: usize) -> Result<Dims, UnevenSplit> {
        // port-added guard: upstream divides by `world` unchecked
        if world == 0 {
            return Err(UnevenSplit::UnevenSplit);
        }
        for n in [c.heads, c.mamba_heads, c.groups, c.experts, c.vocab] {
            if n % world != 0 {
                return Err(UnevenSplit::UnevenSplit);
            }
        }
        if world > c.kv_heads && world % c.kv_heads != 0 {
            return Err(UnevenSplit::UnevenSplit);
        }
        Ok(Dims {
            hidden: c.hidden,
            vocab: c.vocab,
            eps: c.eps,
            world,
            rank,
            heads: c.heads / world,
            kv_heads: (c.kv_heads / world).max(1),
            head_dim: c.head_dim,
            mamba_heads: c.mamba_heads / world,
            mamba_head_dim: c.mamba_head_dim,
            groups: c.groups / world,
            state: c.state,
            conv_kernel: c.conv_kernel,
            dt_min: c.dt_min,
            dt_max: c.dt_max,
            experts: c.experts,
            rank_experts: c.experts / world,
            first_expert: rank * (c.experts / world),
            top_k: c.top_k,
            expert_width: c.expert_width,
            shared_width: c.shared_width,
            routed_scaling: c.routed_scaling,
            norm_topk: c.norm_topk,
            vocab_rows: c.vocab / world,
        })
    }

    /// The MTP head's dimensions: whole on the drafting rank
    /// (`model.zig:103  pub fn whole`).
    #[must_use]
    pub fn whole(d: Dims, c: &Config) -> Dims {
        let mut w = Dims::of(c, 1, 0).expect("one rank splits every dimension");
        w.vocab_rows = d.vocab_rows;
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};

    /// Mirrors `model.zig:166` test "a rank's dimensions: heads, Mamba groups, experts and the vocabulary split; kv heads shared past two".
    #[test]
    fn hip_model_rank_dimensions_split() {
        let mut why = Why::default();
        let c = config::parse(include_bytes!("../fixtures/config.json"), &mut why).unwrap();
        let one = Dims::of(&c, 1, 0).unwrap();
        assert_eq!(10304, one.proj_dim());
        assert_eq!(6144, one.conv_dim());
        let d = Dims::of(&c, 4, 3).unwrap();
        assert_eq!(8, d.heads);
        assert_eq!(1, d.kv_heads);
        assert_eq!(16, d.mamba_heads);
        assert_eq!(2, d.groups);
        assert_eq!(96, d.first_expert);
        assert_eq!(10304 / 4, d.proj_dim());
        assert_eq!(Err(UnevenSplit::UnevenSplit), Dims::of(&c, 3, 0));
        assert_eq!(Err(UnevenSplit::UnevenSplit), Dims::of(&c, 16, 0));
        // the MTP head stays whole on the drafting rank while keeping the rank's vocabulary rows
        let whole = Dims::whole(d, &c);
        assert_eq!(c.vocab, whole.vocab_rows + c.vocab - d.vocab_rows);
        assert_eq!(d.vocab_rows, whole.vocab_rows);
        assert_eq!(10304, whole.proj_dim());
    }
}
