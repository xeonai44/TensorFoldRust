//! The layer plan: each decoder layer's mixer and feed-forward, and the
//! multi-token-prediction layer after them.
//!
//! Port of `zig/src/families/gigachat4/plan.zig` (43 lines).

use crate::config::{Config, MAX_LAYERS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    GatedDeltanet,
    MlaDsa,
    MlaDense,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub mixer: Mixer,
    pub ffn: Ffn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mtp {
    pub index: u32,
    pub sparse: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layers: Vec<Layer>,
    pub n: u32,
    pub mtp: Mtp,
}

impl Plan {
    /// Upstream: `plan.zig  pub fn count`.
    #[must_use]
    pub fn count(&self, kind: Mixer) -> u32 {
        self.layers[..self.n as usize]
            .iter()
            .filter(|l| l.mixer == kind)
            .count() as u32
    }

    /// Upstream: `plan.zig  pub fn dense`.
    #[must_use]
    pub fn dense(&self) -> u32 {
        self.layers[..self.n as usize]
            .iter()
            .filter(|l| l.ffn == Ffn::Dense)
            .count() as u32
    }
}

/// Upstream: `plan.zig  pub fn build`.
#[must_use]
pub fn build(c: &Config) -> Plan {
    let mut layers = Vec::with_capacity(MAX_LAYERS);
    for i in 0..c.layers as usize {
        let mixer = if !c.is_mla(i) {
            Mixer::GatedDeltanet
        } else if c.is_dsa(i) {
            Mixer::MlaDsa
        } else {
            Mixer::MlaDense
        };
        layers.push(Layer {
            mixer,
            ffn: if c.is_dense(i) { Ffn::Dense } else { Ffn::Moe },
        });
    }
    Plan {
        layers,
        n: c.layers,
        mtp: Mtp {
            index: c.layers,
            sparse: false,
        },
    }
}
