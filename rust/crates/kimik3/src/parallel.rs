//! How a K3 deployment splits work over nodes: heads and intermediates by
//! column, o/down by row, experts by set.
//!
//! Port of `zig/src/families/kimi_k3/parallel.zig` (94 lines) — the split
//! plan and the cluster's weight rules (host math, no Metal).

/// What a node holds of a weight: all of it, a slice of its output rows
/// (columns), or of its inputs (rows) (upstream parallel.zig:5  Split).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Replicated,
    Columns,
    Rows,
}

/// After a row-split projection the nodes' fp32 partials are summed (fixed
/// node order), then rounded to bf16 (upstream parallel.zig:8  Sync).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sync {
    None,
    AllReduce,
    AllGather,
}

/// [lo, hi) of one split (upstream parallel.zig:10  Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub lo: u32,
    pub hi: u32,
}

/// One node's share of a tensor-, expert- and pipeline-parallel deployment
/// (upstream parallel.zig:13  Plan).
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub tp: u32,
    pub rank: u32,
    pub ep: u32,
    pub ep_rank: u32,
    pub first_layer: u32,
    pub last_layer: u32,
}

impl Default for Plan {
    fn default() -> Self {
        Plan {
            tp: 1,
            rank: 0,
            ep: 1,
            ep_rank: 0,
            first_layer: 0,
            last_layer: u32::MAX,
        }
    }
}

impl Plan {
    /// [lo, hi) of `n` units split as evenly as whole units allow, earlier
    /// ranks taking the remainder (upstream parallel.zig:22  share).
    pub fn share(n: u32, parts: u32, rank: u32) -> Part {
        let base = n / parts;
        let extra = n % parts;
        let lo = rank * base + rank.min(extra);
        Part {
            lo,
            hi: lo + base + (rank < extra) as u32,
        }
    }

    pub fn kda_heads(&self, c: &crate::config::Config) -> Part {
        Self::share(c.kda_heads, self.tp, self.rank)
    }

    pub fn mla_heads(&self, c: &crate::config::Config) -> Part {
        Self::share(c.mla_heads, self.tp, self.rank)
    }

    /// The shared experts' intermediate columns, in 32-wide units (the row
    /// kernels' lane block) (upstream parallel.zig:30  sharedCols).
    pub fn shared_cols(&self, c: &crate::config::Config) -> Part {
        let s = Self::share(c.shared_inter / 32, self.tp, self.rank);
        Part { lo: s.lo * 32, hi: s.hi * 32 }
    }

    pub fn dense_cols(&self, c: &crate::config::Config) -> Part {
        let s = Self::share(c.dense_inter / 32, self.tp, self.rank);
        Part { lo: s.lo * 32, hi: s.hi * 32 }
    }

    /// LM head vocabulary rows; each node's logits are gathered (or each
    /// node's best token compared) (upstream parallel.zig:37  vocab).
    pub fn vocab(&self, c: &crate::config::Config) -> Part {
        Self::share(c.vocab, self.tp, self.rank)
    }

    /// The routed experts this node owns: router, plan and combine see
    /// all, the expert kernels only these (upstream parallel.zig:41
    /// experts).
    pub fn experts(&self, c: &crate::config::Config) -> Part {
        Self::share(c.experts, self.ep, self.ep_rank)
    }

    pub fn owns_layer(&self, i: u32) -> bool {
        i >= self.first_layer && i < self.last_layer
    }
}

/// Each weight's split, and where a layer synchronises: the cluster layer's
/// map of K3 (upstream parallel.zig:47  rules).
pub struct Rule {
    pub tensor: &'static str,
    pub split: Split,
    pub sync: Sync,
}

pub const RULES: [Rule; 12] = [
    Rule { tensor: "self_attn.{q,k,v,g}_proj, f_b_proj, b_proj (KDA)", split: Split::Columns, sync: Sync::None },
    Rule { tensor: "self_attn.{A_log,dt_bias,conv1d} and the KDA state (per head)", split: Split::Columns, sync: Sync::None },
    Rule { tensor: "self_attn.f_a_proj, o_norm (KDA)", split: Split::Replicated, sync: Sync::None },
    Rule { tensor: "self_attn.q_a_proj, kv_a_proj_with_mqa, their norms, the latent cache (MLA)", split: Split::Replicated, sync: Sync::None },
    Rule { tensor: "self_attn.q_b_proj, kv_b_proj, g_proj (MLA, by head)", split: Split::Columns, sync: Sync::None },
    Rule { tensor: "self_attn.o_proj (both kinds)", split: Split::Rows, sync: Sync::AllReduce },
    Rule { tensor: "mlp.{gate,up}_proj, shared_experts.{gate,up}_proj", split: Split::Columns, sync: Sync::None },
    Rule { tensor: "mlp.down_proj, shared_experts.down_proj", split: Split::Rows, sync: Sync::AllReduce },
    Rule { tensor: "block_sparse_moe.gate, routed_expert_{down,up}_proj, routed_expert_norm", split: Split::Replicated, sync: Sync::None },
    Rule { tensor: "block_sparse_moe.experts.* (a set a node, fp32 partial latent sums)", split: Split::Columns, sync: Sync::AllReduce },
    Rule { tensor: "lm_head (by vocabulary)", split: Split::Columns, sync: Sync::AllGather },
    Rule { tensor: "embed_tokens, norms, attention-residual weights", split: Split::Replicated, sync: Sync::None },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    /// Shares cover every unit once (upstream parallel.zig's test).
    #[test]
    fn shares_cover_every_unit_once() {
        let c = Config::default();
        for n in [1u32, 2, 3, 4, 8] {
            let mut next = 0u32;
            for r in 0..n {
                let p = Plan {
                    tp: n,
                    rank: r,
                    ep: n,
                    ep_rank: r,
                    ..Plan::default()
                };
                assert_eq!(next, p.kda_heads(&c).lo);
                next = p.kda_heads(&c).hi;
            }
            assert_eq!(c.kda_heads, next);
        }
        let p = Plan {
            tp: 4,
            rank: 3,
            ep: 4,
            ep_rank: 3,
            ..Plan::default()
        };
        assert_eq!(Part { lo: 672, hi: 896 }, p.experts(&c));
        assert_eq!(Part { lo: 4608, hi: 6144 }, p.shared_cols(&c));
    }
}
