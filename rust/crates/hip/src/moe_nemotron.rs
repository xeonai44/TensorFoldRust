//! Nemotron-H's MoE on `moe`'s plan and products: a sigmoid pick with a
//! bias, relu^2 experts, the shared one at 1.
//!
//! Port of the host-visible layer geometry and `whole` admission of
//! `zig/src/hip/moe_nemotron.zig` (185 lines). The kernel launches stay with
//! the recorded device walks.

/// One projection's geometry (upstream `ops.Tensor`/`ops.Projection` shapes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub n: usize,
    pub k: usize,
}

/// A layer's router and this rank's experts as the checkpoint stores them.
///
/// Upstream: `moe_nemotron.zig:14  pub const Layer`.
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    /// gate.weight in fp32, (experts, D): every routed expert, on every rank.
    pub router: u64,
    /// e_score_correction_bias in fp32, (experts): it ranks the experts and leaves their weights alone.
    pub bias: u64,
    /// switch_mlp.fc1 (own, NI, D) and fc2 (own, D, NI): this rank's experts from `first`.
    pub fc1: Projection,
    pub fc2: Projection,
    /// shared_experts.up_proj (SW, D) and down_proj (D, SW); None on ranks without the shared expert.
    pub shared_up: Option<Projection>,
    pub shared_down: Option<Projection>,
    pub experts: usize,
    pub first: usize,
    pub own: usize,
    pub top_k: usize,
    /// routed_scaling_factor.
    pub scaling: f32,
    /// norm_topk_prob: the picked scores over their sum before the scaling.
    pub norm: bool,
    /// The output is this rank's fp32 share of a sum over ranks, not the activation.
    pub share: bool,
    /// Plan the rows' own pairs, not a power-of-two bucket's (no graph replays the launches at other row counts).
    pub exact: bool,
    /// One row's relu^2 as the product's epilogue; false keeps it a launch of its own (the epilogue's reference).
    pub epilogue: bool,
    /// One row's routed fc1 and shared up in one launch; false keeps two (the pair's reference).
    pub pair: bool,
}

impl Layer {
    /// A rank holds the whole layer only with every expert from the first.
    ///
    /// Upstream: `moe_nemotron.zig:49  fn whole`.
    pub fn whole(&self) -> bool {
        self.first == 0 && self.own == self.experts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `moe_nemotron.zig:185  test "a rank holds the whole layer only with every expert from the first"`.
    #[test]
    fn a_rank_holds_the_whole_layer_only_with_every_expert_from_the_first() {
        let p = Projection { n: 1, k: 1 };
        let l = Layer {
            router: 0,
            bias: 0,
            fc1: p,
            fc2: p,
            shared_up: None,
            shared_down: None,
            experts: 128,
            first: 0,
            own: 128,
            top_k: 6,
            scaling: 2.5,
            norm: true,
            share: false,
            exact: false,
            epilogue: true,
            pair: true,
        };
        assert!(l.whole());
        let mut r = l;
        r.first = 64;
        r.own = 64;
        assert!(!r.whole());
    }
}
