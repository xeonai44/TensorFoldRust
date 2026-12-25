//! GigaChat 4's normalizations by site: which kind each site runs, its width,
//! epsilon and gate constant.
//!
//! Port of `zig/src/families/gigachat4/norms.zig` (65 lines).

use crate::config::Config;

/// GatedNorm's gate width: up [16, n] and down [n, 16] beside each GatedNorm weight.
pub const GATE_RANK: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gated,
    Rms,
    GatedRmsSigmoid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Input,
    PostSelfAttn,
    PostAttention,
    PostFeedforward,
    Qa,
    KvA,
    Final,
    MtpEmbed,
    MtpHidden,
    MtpHead,
    IndexKey,
    DeltaOutput,
}

/// Upstream: `norms.zig  pub fn kind`.
pub fn kind(s: Site) -> Kind {
    match s {
        Site::IndexKey => Kind::Rms,
        Site::DeltaOutput => Kind::GatedRmsSigmoid,
        _ => Kind::Gated,
    }
}

/// The elements one norm row covers at `s`.
///
/// Upstream: `norms.zig  pub fn width`.
pub fn width(c: &Config, s: Site) -> u32 {
    match s {
        Site::Qa => c.mla.q_lora,
        Site::KvA => c.mla.kv_lora,
        Site::IndexKey => c.index.dim,
        Site::DeltaOutput => c.delta.value_dim,
        _ => c.hidden,
    }
}

/// Upstream: `norms.zig  pub fn eps`.
pub fn eps(c: &Config, s: Site) -> f64 {
    match s {
        Site::IndexKey => c.index.eps,
        Site::DeltaOutput => c.delta.eps,
        _ => c.norm.eps,
    }
}

/// What the normalized row is multiplied by after its gate.
///
/// Upstream: `norms.zig  pub fn gateConstant`.
pub fn gate_constant(c: &Config, s: Site) -> f64 {
    match kind(s) {
        Kind::Gated => c.norm.gating_weight,
        Kind::GatedRmsSigmoid => c.delta.gate_scale,
        Kind::Rms => 1.0,
    }
}
