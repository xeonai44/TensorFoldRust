//! The layer plan: HCA or DSA attention and a dense or MoE feed-forward per
//! layer, and the draft head's layers.
//!
//! Port of `zig/src/families/ernie5_5/plan.zig` (50 lines).

use crate::config::{Config, MAX_LAYERS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Hca,
    Dsa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub attention: Attention,
    pub ffn: Ffn,
    /// Tokens per compressed key of an HCA layer; 0 on a DSA layer.
    pub ratio: u32,
}

/// Upstream: `plan.zig:12  pub const Plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layers: [Layer; MAX_LAYERS],
    pub n: u32,
    /// The bundled draft head's layers: one per tapped target layer, each
    /// attending in its window.
    pub draft_layers: u32,
}

impl Default for Plan {
    fn default() -> Self {
        Plan {
            layers: [Layer {
                attention: Attention::Hca,
                ffn: Ffn::Dense,
                ratio: 0,
            }; MAX_LAYERS],
            n: 0,
            draft_layers: 0,
        }
    }
}

impl Plan {
    /// Upstream: `plan.zig:18  pub fn count`.
    #[must_use]
    pub fn count(&self, kind: Attention) -> u32 {
        self.layers[..self.n as usize]
            .iter()
            .filter(|l| l.attention == kind)
            .count() as u32
    }
}

/// Upstream: `plan.zig:25  pub fn build`.
#[must_use]
pub fn build(c: &Config) -> Plan {
    let mut p = Plan {
        n: c.layers,
        draft_layers: c.dspark.taps_n,
        ..Plan::default()
    };
    for i in 0..c.layers {
        let dsa = c.is_dsa(i);
        p.layers[i as usize] = Layer {
            attention: if dsa { Attention::Dsa } else { Attention::Hca },
            ffn: if c.is_dense(i) { Ffn::Dense } else { Ffn::Moe },
            ratio: if dsa { 0 } else { c.compress[i as usize] as u32 },
        };
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{parse, Problem};
    use crate::config_edit::RELEASE_JSON;

    #[test]
    fn the_release_plan_37_hca_and_6_dsa_layers_one_dense_mlp_first_a_three_layer_draft() {
        // Mirrors plan.zig:39.
        let mut pr = Problem::default();
        let c = parse(RELEASE_JSON, &mut pr).expect("release");
        let p = build(&c);
        assert_eq!(37, p.count(Attention::Hca));
        assert_eq!(6, p.count(Attention::Dsa));
        assert_eq!(
            Layer {
                attention: Attention::Hca,
                ffn: Ffn::Dense,
                ratio: 128
            },
            p.layers[0]
        );
        assert_eq!(
            Layer {
                attention: Attention::Dsa,
                ffn: Ffn::Moe,
                ratio: 0
            },
            p.layers[7]
        );
        assert_eq!(
            Layer {
                attention: Attention::Dsa,
                ffn: Ffn::Moe,
                ratio: 0
            },
            p.layers[42]
        );
        assert_eq!(3, p.draft_layers);
    }
}
