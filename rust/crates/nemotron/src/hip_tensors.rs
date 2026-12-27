//! Nemotron-H's tensor names as upstream's loaders read them, and those a
//! checkpoint must hold.
//!
//! Port of `zig/src/families/nemotron/hip/tensors.zig` (144 lines) and its
//! test.

use crate::config::{Config, Kind};

pub const EMBED: &str = "backbone.embeddings";
pub const NORM_F: &str = "backbone.norm_f.weight";
pub const LM_HEAD: &str = "lm_head";
/// The MTP head's file beside the shards; its names have no `backbone.` prefix.
pub const MTP_FILE: &str = "mtp-4bit.safetensors";

/// Whether a checkpoint's token table is stored unquantized (weight tensor with
/// no scales).
///
/// Upstream: `tensors.zig:16  pub fn hasBf16Embed`.
#[must_use]
pub fn has_bf16_embed(has_weight: bool, has_scales: bool) -> bool {
    has_weight && !has_scales
}

/// Block `i`'s stem: its norm is `{stem}.norm.weight`, its mixer's tensors
/// `{stem}.mixer.*`.
///
/// Upstream: `tensors.zig:21  pub fn layer`.
#[must_use]
pub fn layer(i: usize) -> String {
    format!("backbone.layers.{i}")
}

/// The Mamba-2 mixer under `{stem}.mixer.`: two projections, then its float
/// vectors (upstream `tensors.zig:25  pub const mamba`).
pub mod mamba {
    pub const IN_PROJ: &str = "in_proj";
    pub const OUT_PROJ: &str = "out_proj";
    pub const CONV_W: &str = "conv1d.weight";
    pub const CONV_B: &str = "conv1d.bias";
    pub const A_LOG: &str = "A_log";
    pub const D: &str = "D";
    pub const DT_BIAS: &str = "dt_bias";
    pub const NORM: &str = "norm.weight";
    pub const PROJECTIONS: &[&str] = &[IN_PROJ, OUT_PROJ];
    pub const VECTORS: &[&str] = &[CONV_W, CONV_B, A_LOG, D, DT_BIAS, NORM];
}

/// The attention mixer under `{stem}.mixer.`: no norms and no rotary
/// embedding in Nemotron-H (upstream `tensors.zig:39  pub const attention`).
pub mod attention {
    pub const Q: &str = "q_proj";
    pub const K: &str = "k_proj";
    pub const V: &str = "v_proj";
    pub const O: &str = "o_proj";
    pub const PROJECTIONS: &[&str] = &[Q, K, V, O];
    pub const VECTORS: &[&str] = &[];
}

/// The MoE mixer under `{stem}.mixer.`: router, its score bias, routed stacks
/// and the shared expert (relu2, no gate) (upstream `tensors.zig:48  pub const moe`).
pub mod moe {
    pub const ROUTER: &str = "gate.weight";
    pub const BIAS: &str = "gate.e_score_correction_bias";
    pub const FC1: &str = "switch_mlp.fc1";
    pub const FC2: &str = "switch_mlp.fc2";
    pub const SHARED_UP: &str = "shared_experts.up_proj";
    pub const SHARED_DOWN: &str = "shared_experts.down_proj";
    pub const PROJECTIONS: &[&str] = &[FC1, FC2, SHARED_UP, SHARED_DOWN];
    pub const VECTORS: &[&str] = &[ROUTER, BIAS];
}

/// The MTP head in mtp-4bit.safetensors: layer 0 holds its input norms,
/// eh_proj and attention, layer 1 its MoE (upstream `tensors.zig:58  pub const mtp`).
pub mod mtp {
    pub const ENORM: &str = "layers.0.enorm.weight";
    pub const HNORM: &str = "layers.0.hnorm.weight";
    pub const EH_PROJ: &str = "layers.0.eh_proj";
    pub const ATTN_NORM: &str = "layers.0.norm.weight";
    pub const ATTN: &str = "layers.0.mixer";
    pub const MOE_NORM: &str = "layers.1.norm.weight";
    pub const MOE_STEM: &str = "layers.1.mixer";
    pub const FINAL_NORM: &str = "layers.1.final_layernorm.weight";
}

/// The affine parts of a projection `p`: `{p}.weight` (u32 words),
/// `{p}.scales` and `{p}.biases` (upstream `tensors.zig:69  pub const parts`).
pub const PARTS: &[&str] = &["weight", "scales", "biases"];

/// What each kind's mixer stores: its projections (three tensors each) and its
/// plain tensors (upstream `tensors.zig:72  pub fn mixerNames`).
#[must_use]
pub fn mixer_names(kind: Kind) -> (&'static [&'static str], &'static [&'static str]) {
    match kind {
        Kind::Mamba => (mamba::PROJECTIONS, mamba::VECTORS),
        Kind::Attention => (attention::PROJECTIONS, attention::VECTORS),
        Kind::Moe => (moe::PROJECTIONS, moe::VECTORS),
    }
}

/// Calls `f(name)` for every tensor name the text checkpoint of `c` holds, in
/// no set order (upstream `tensors.zig:81  pub fn eachText`).
pub fn each_text(c: &Config, f: &mut impl FnMut(&str)) {
    for p in PARTS {
        // a bf16 token table is its weight alone
        if !c.embed_bf16 || *p == "weight" {
            f(&format!("{EMBED}.{p}"));
        }
        f(&format!("{LM_HEAD}.{p}"));
    }
    f(NORM_F);
    for (i, kind) in c.kinds[..c.layers].iter().enumerate() {
        let stem = layer(i);
        f(&format!("{stem}.norm.weight"));
        each_mixer(*kind, &stem, f);
    }
}

/// Every tensor of one mixer of `kind` under `{stem}.mixer.`.
///
/// Upstream: `tensors.zig:99  pub fn eachMixer`.
pub fn each_mixer(kind: Kind, stem: &str, f: &mut impl FnMut(&str)) {
    let (projections, vectors) = mixer_names(kind);
    for p in projections {
        for s in PARTS {
            f(&format!("{stem}.mixer.{p}.{s}"));
        }
    }
    for v in vectors {
        f(&format!("{stem}.mixer.{v}"));
    }
}

/// Every tensor name of the MTP head's file.
///
/// Upstream: `tensors.zig:114  pub fn eachMtp`.
pub fn each_mtp(f: &mut impl FnMut(&str)) {
    for n in [
        mtp::ENORM,
        mtp::HNORM,
        mtp::ATTN_NORM,
        mtp::MOE_NORM,
        mtp::FINAL_NORM,
    ] {
        f(n);
    }
    for s in PARTS {
        f(&format!("{}.{s}", mtp::EH_PROJ));
    }
    each_mixer(Kind::Attention, "layers.0", f);
    each_mixer(Kind::Moe, "layers.1", f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Why;

    /// Mirrors `tensors.zig:131` test "the names cover every tensor of the stock checkpoint and its MTP head".
    #[test]
    fn names_cover_stock_checkpoint_and_mtp_head() {
        let mut why = Why::default();
        let c = crate::config::parse(
            include_bytes!("../fixtures/config.json"),
            &mut why,
        )
        .unwrap();
        let mut text = 0usize;
        each_text(&c, &mut |_| text += 1);
        // the stock index's 729: 23 Mamba mixers of 12 tensors, 23 MoE of 14, 6 attention of 12, 52 norms and 7 more
        assert_eq!(729, text);
        assert_eq!(23 * 12 + 23 * 14 + 6 * 12 + 52 + 7, text);
        let mut head = 0usize;
        each_mtp(&mut |_| head += 1);
        assert_eq!(34, head);
    }
}
