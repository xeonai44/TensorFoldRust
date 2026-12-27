//! Flash Next on a HIP rank: the dimensions this rank sees.
//!
//! Port of the host half of `zig/src/families/flashnext/hip/model.zig`
//! (`Dims`, `Dims.wide`, `Dims.convWidth`, `Dims.of`, and its two tests).
//! Device weights, projections and the per-layer structs remain on the HIP
//! engine.

use crate::config::{self, Gate, Kind};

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

/// The DeltaNet norm's output gate (`zig/src/hip/ops/norms.zig:25`).
pub type NormGate = Gate;

/// Why the rank split failed (`error{UnevenSplit}`).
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

/// The dimensions of the checkpoint, and this rank's share of the heads
/// tensor parallelism splits.
///
/// Upstream: `model.zig:11  pub const Dims`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dims {
    pub hidden: usize,
    pub streams: usize,
    pub low: usize,
    pub vocab: usize,
    pub layers: usize,
    pub eps: f32,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary: usize,
    pub theta: f32,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_ratio: usize,
    pub index_top: usize,
    pub ple_dim: usize,
    pub ple_taps: usize,
    pub ngram: usize,
    /// The rank's slice of the vocabulary rows of the head.
    pub vocab_rows: usize,
    /// The DeltaNet norm's output gate, as the checkpoint's `output_gate_type` names it.
    pub gate: NormGate,
}

impl Dims {
    /// Upstream: `model.zig:40  pub fn wide`.
    #[must_use]
    pub fn wide(&self) -> usize {
        self.hidden * self.streams
    }

    /// Upstream: `model.zig:44  pub fn convWidth`.
    #[must_use]
    pub fn conv_width(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    /// This rank's dimensions: query, value and key heads by rank, a kv
    /// head held by `world / kv_heads` ranks.
    ///
    /// Upstream: `model.zig:49  pub fn of`.
    pub fn of(c: &config::Config, world: usize) -> Result<Dims, UnevenSplit> {
        for n in [c.heads, c.key_heads, c.value_heads, c.vocab] {
            if n % world != 0 {
                return Err(UnevenSplit::UnevenSplit);
            }
        }
        if world > c.kv_heads && world % c.kv_heads != 0 {
            return Err(UnevenSplit::UnevenSplit);
        }
        Ok(Dims {
            hidden: c.hidden,
            streams: c.hc_count,
            low: c.hc_lowrank,
            vocab: c.vocab,
            layers: c.layers,
            eps: c.eps,
            heads: c.heads / world,
            kv_heads: 1.max(c.kv_heads / world),
            head_dim: c.head_dim,
            rotary: c.rotary_dim,
            theta: c.rope_theta as f32,
            key_heads: c.key_heads / world,
            value_heads: c.value_heads / world,
            key_dim: c.key_dim,
            value_dim: c.value_dim,
            conv: c.conv,
            index_heads: c.index_heads,
            index_dim: c.index_dim,
            index_ratio: c.index_ratio,
            index_top: c.index_budget / c.index_ratio,
            ple_dim: c.ple_dim,
            ple_taps: c.ple_conv,
            ngram: c.ngram,
            vocab_rows: c.vocab / world,
            gate: match c.gate {
                Gate::Sigmoid => Gate::Sigmoid,
                Gate::Silu => Gate::Silu,
            },
        })
    }

    /// The layer kinds as booleans (`true` = linear attention), as the
    /// cache layout takes them.
    pub fn linear_kinds(c: &config::Config) -> Result<Vec<bool>, config::Error> {
        let mut kinds = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            kinds.push(c.kind(i)? == Kind::LinearAttention);
        }
        Ok(kinds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    /// Mirrors `model.zig:153  test "a rank's dimensions: heads, value heads and the vocabulary split, the kv heads held two ranks a head"`.
    #[test]
    fn rank_dimensions_split_heads_value_heads_and_vocabulary() {
        let c = config::parse(FIXTURE).unwrap();
        let d = Dims::of(&c, 4).unwrap();
        assert_eq!(d.heads, 6);
        assert_eq!(d.kv_heads, 1);
        assert_eq!(d.value_heads, 12);
        assert_eq!(d.key_heads, 4);
        assert_eq!(d.index_top, 512);
        assert_eq!(d.conv_width(), 2 * 4 * 128 + 12 * 128);
        assert_eq!(Dims::of(&c, 3), Err(UnevenSplit::UnevenSplit));
        assert_eq!(d.gate, Gate::Sigmoid);
    }

    /// Mirrors `model.zig:167  test "the DeltaNet norm's gate is the one the checkpoint declares: a SiLU checkpoint runs SiLU"`.
    #[test]
    fn delta_net_norm_gate_follows_checkpoint() {
        let fixture = std::str::from_utf8(FIXTURE).unwrap();
        let sigmoid = "\"output_gate_type\": \"sigmoid\"";
        let text = fixture.replace(sigmoid, "\"output_gate_type\": \"silu\"");
        assert_ne!(text, fixture);
        let c = config::parse(text.as_bytes()).unwrap();
        assert_eq!(Dims::of(&c, 1).unwrap().gate, Gate::Silu);
        assert_eq!(Dims::of(&c, 4).unwrap().gate, Gate::Silu);
    }
}
