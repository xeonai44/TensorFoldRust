//! Flash Next's tensors as the HIP loader reads them: names, shapes and
//! centred norm storage.
//!
//! Port of `zig/src/families/flashnext/hip/tensors.zig` (206 lines) and its
//! two tests.

use crate::config::{self, Config};

/// Every text tensor's prefix (the vision tower's sit outside it).
///
/// Upstream: `tensors.zig:6  pub const root`.
pub const ROOT: &str = "language_model.";
/// Upstream: `tensors.zig:7  pub const embed`.
pub const EMBED: &str = "language_model.model.embed_tokens";
/// Upstream: `tensors.zig:8  pub const lm_head`.
pub const LM_HEAD: &str = "language_model.lm_head";
/// Upstream: `tensors.zig:9  pub const mixer`.
pub const MIXER: &str = "language_model.model.hyper_connection_mixer";

/// Decoder layer `i`'s stem.
///
/// Upstream: `tensors.zig:12  pub fn layer`.
#[must_use]
pub fn layer(i: usize) -> String {
    format!("language_model.model.layers.{i}")
}

/// The MTP head's tensors (one decoder layer, `layer0`) as suffixes under
/// the root `index.mtpRoot` names.
///
/// Upstream: `tensors.zig:17  pub const mtp`.
pub mod mtp {
    pub const LAYER0: &str = "layers.0";
    pub const FC_EMBEDDING: &str = "fc_embedding";
    pub const FC_HIDDEN: &str = "fc_hidden";
    pub const NORM_EMBEDDING: &str = "pre_fc_norm_embedding.weight";
    pub const NORM_HIDDEN: &str = "pre_fc_norm_hidden.weight";
    pub const MIXER: &str = "hyper_connection_mixer";
}

/// A hyper-connection under a layer's stem (`attn` or `mlp`) or the
/// mixers: its norm and projections.
///
/// Upstream: `tensors.zig:27  pub const hc`.
pub mod hc {
    pub const ATTN: &str = "attn_hyper_connection";
    pub const MLP: &str = "mlp_hyper_connection";
    pub const NORM: &str = "hc_norm.weight";
    pub const DOWN: &str = "input_mix_weight_down";
    pub const UP: &str = "input_mix_weight_up";
    pub const INJECT: &str = "block_inject_weight";
}

/// The MoE block under a layer's stem: the router, the shared expert's gate
/// and projections, the routed experts.
///
/// Upstream: `tensors.zig:37  pub const moe`.
pub mod moe {
    pub const PREFIX: &str = "mlp.";
    pub const GATE: &str = "mlp.gate";
    pub const SHARED_GATE: &str = "mlp.shared_expert_gate";
    pub const SHARED: [&str; 3] = [
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ];
    pub const ROUTED: [&str; 3] = [
        "mlp.switch_mlp.gate_proj",
        "mlp.switch_mlp.up_proj",
        "mlp.switch_mlp.down_proj",
    ];
}

/// The Gated DeltaNet block under a layer's stem.
///
/// Upstream: `tensors.zig:54  pub const linear`.
pub mod linear {
    pub const QKV: &str = "linear_attn.in_proj_qkv";
    pub const Z: &str = "linear_attn.in_proj_z";
    pub const B: &str = "linear_attn.in_proj_b";
    pub const A: &str = "linear_attn.in_proj_a";
    pub const OUT: &str = "linear_attn.out_proj";
    pub const A_LOG: &str = "linear_attn.A_log";
    pub const DT_BIAS: &str = "linear_attn.dt_bias";
    pub const CONV: &str = "linear_attn.conv1d.weight";
    pub const NORM: &str = "linear_attn.norm.weight";
    /// The input projections in the order they share one product.
    pub const INPUTS: [&str; 4] = [QKV, Z, B, A];
}

/// The sparse attention block under a layer's stem, with its indexer.
///
/// Upstream: `tensors.zig:69  pub const sparse`.
pub mod sparse {
    pub const Q: &str = "self_attn.q_proj";
    pub const K: &str = "self_attn.k_proj";
    pub const V: &str = "self_attn.v_proj";
    pub const O: &str = "self_attn.o_proj";
    pub const INDEX: &str = "self_attn.indexer.index_qk_proj";
    pub const Q_NORM: &str = "self_attn.q_norm.weight";
    pub const K_NORM: &str = "self_attn.k_norm.weight";
    pub const IQ_NORM: &str = "self_attn.indexer.q_layernorm.weight";
    pub const IK_NORM: &str = "self_attn.indexer.k_layernorm.weight";
    /// The input projections in the order they share one product.
    pub const INPUTS: [&str; 4] = [Q, K, V, INDEX];
}

/// The n-gram (PLE) block under its layer's stem.
///
/// Upstream: `tensors.zig:84  pub const ple`.
pub mod ple {
    pub const KEY: &str = "ple.key_proj";
    pub const VALUE: &str = "ple.value_proj";
    pub const NORM_KEY: &str = "ple.norm_key.weight";
    pub const NORM_QUERY: &str = "ple.norm_query.weight";
    pub const NORM_CONV: &str = "ple.norm_conv.weight";
    pub const CONV: &str = "ple.conv1d.weight";
    pub const VECTORS: [&str; 7] = [
        CONV,
        NORM_CONV,
        NORM_KEY,
        NORM_QUERY,
        "ple.ple_embedding.layer_multipliers",
        "ple.ple_embedding.ngram_heads_offsets",
        "ple.ple_embedding.ngram_heads_vocab_sizes",
    ];

    /// Shard `i` of the tables under `spelling` (`shard_` or `shards.`),
    /// without its `.weight`/`.scales`/`.biases`.
    ///
    /// Upstream: `tensors.zig:102  pub fn table`.
    #[must_use]
    pub fn table(layer_stem: &str, spelling: &str, i: usize) -> String {
        format!("{layer_stem}.ple.ple_embedding.ngram_embedding.{spelling}{i}")
    }
}

/// A projection's output rows and input width.
///
/// Upstream: `tensors.zig:108  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub n: usize,
    pub k: usize,
}

/// The shape of the projection named `suffix` (one of the names above), or
/// none for a name this table does not size.
///
/// Upstream: `tensors.zig:111  pub fn shape`.
pub fn shape(c: &Config, suffix: &str) -> Result<Option<Shape>, config::Error> {
    let wide = c.wide()?;
    let kw = c.key_heads * c.key_dim;
    let vw = c.value_heads * c.value_dim;
    let table: [(&str, Shape); 19] = [
        (hc::DOWN, Shape { n: c.hc_lowrank, k: wide }),
        (hc::UP, Shape { n: wide, k: c.hc_lowrank }),
        (hc::INJECT, Shape { n: c.hc_count, k: wide }),
        (linear::QKV, Shape { n: 2 * kw + vw, k: c.hidden }),
        (linear::Z, Shape { n: vw, k: c.hidden }),
        (linear::A, Shape { n: c.value_heads, k: c.hidden }),
        (linear::B, Shape { n: c.value_heads, k: c.hidden }),
        (linear::OUT, Shape { n: c.hidden, k: vw }),
        (sparse::Q, Shape { n: 2 * c.heads * c.head_dim, k: c.hidden }),
        (sparse::K, Shape { n: c.kv_heads * c.head_dim, k: c.hidden }),
        (sparse::V, Shape { n: c.kv_heads * c.head_dim, k: c.hidden }),
        (sparse::O, Shape { n: c.hidden, k: c.heads * c.head_dim }),
        (
            sparse::INDEX,
            Shape {
                n: (c.index_heads + c.index_kv_heads) * c.index_dim,
                k: c.hidden,
            },
        ),
        (ple::KEY, Shape { n: wide, k: c.ple_dim }),
        (ple::VALUE, Shape { n: c.hidden, k: c.ple_dim }),
        (EMBED, Shape { n: c.vocab, k: c.hidden }),
        (LM_HEAD, Shape { n: c.vocab, k: c.hidden }),
        (mtp::FC_EMBEDDING, Shape { n: c.hidden, k: c.hidden }),
        (mtp::FC_HIDDEN, Shape { n: c.hidden, k: c.hidden }),
    ];
    for (name, s) in table {
        if suffix.ends_with(name) {
            return Ok(Some(s));
        }
    }
    Ok(None)
}

/// Why the norm storage check refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormError {
    AmbiguousNormStorage,
}

impl std::fmt::Display for NormError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AmbiguousNormStorage")
    }
}

impl std::error::Error for NormError {}

/// Gamma (true) or gamma - 1 stored, from the layers' attention hc norm
/// means: under 8 say zero, a mix is refused.
///
/// Upstream: `tensors.zig:141  pub fn normsAroundOne`.
pub fn norms_around_one(means: &mut [f64]) -> Result<bool, NormError> {
    if means.len() < 8 {
        return Ok(false);
    }
    let mut above = 0usize;
    for &m in means.iter() {
        if m > 0.5 {
            above += 1;
        }
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = means[means.len() / 2];
    let share = above as f64 / means.len() as f64;
    let around_one = share >= 0.9 && (0.75..=1.5).contains(&median);
    let around_zero = share <= 0.1 && (-0.5..=0.25).contains(&median);
    if !around_one && !around_zero {
        return Err(NormError::AmbiguousNormStorage);
    }
    Ok(around_one)
}

/// A centred norm's scale from its stored value: 1 + w, w the stored value
/// less one when gamma is stored.
///
/// Upstream: `tensors.zig:157  pub fn centred`.
#[must_use]
pub fn centred(stored: f32, around_one: bool) -> f32 {
    let w = if around_one { stored - 1.0 } else { stored };
    1.0 + w
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    /// Mirrors `tensors.zig:162  test "every sized projection of the 4-bit checkpoint has the shape its config gives"`.
    #[test]
    fn sized_projections_match_config_shapes() {
        let c = config::parse(FIXTURE).unwrap();
        let want = [
            (hc::DOWN, Shape { n: 320, k: 10240 }),
            (hc::UP, Shape { n: 10240, k: 320 }),
            (hc::INJECT, Shape { n: 4, k: 10240 }),
            (linear::QKV, Shape { n: 10240, k: 2560 }),
            (linear::Z, Shape { n: 6144, k: 2560 }),
            (linear::A, Shape { n: 48, k: 2560 }),
            (linear::OUT, Shape { n: 2560, k: 6144 }),
            (sparse::Q, Shape { n: 12288, k: 2560 }),
            (sparse::K, Shape { n: 512, k: 2560 }),
            (sparse::O, Shape { n: 2560, k: 6144 }),
            (sparse::INDEX, Shape { n: 640, k: 2560 }),
            (ple::KEY, Shape { n: 10240, k: 2560 }),
            (ple::VALUE, Shape { n: 2560, k: 2560 }),
            (LM_HEAD, Shape { n: 248320, k: 2560 }),
            (mtp::FC_HIDDEN, Shape { n: 2560, k: 2560 }),
        ];
        for (name, s) in want {
            assert_eq!(shape(&c, name).unwrap(), Some(s));
        }
        assert_eq!(shape(&c, moe::GATE).unwrap(), None);
    }

    /// Mirrors `tensors.zig:195  test "norm storage: gamma near one, gamma - 1 near zero, a mix refused, few layers around zero"`.
    #[test]
    fn norm_storage_modes() {
        let mut one = [1.0, 0.9, 1.1, 1.0, 1.2, 0.95, 1.0, 1.05];
        assert!(norms_around_one(&mut one).unwrap());
        let mut zero = [0.0, 0.1, -0.1, 0.0, 0.2, 0.05, 0.0, 0.02];
        assert!(!norms_around_one(&mut zero).unwrap());
        let mut mixed = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        assert_eq!(
            norms_around_one(&mut mixed),
            Err(NormError::AmbiguousNormStorage)
        );
        let mut few = [1.0, 1.0];
        assert!(!norms_around_one(&mut few).unwrap());
        assert_eq!(centred(1.25, false), 2.25);
        assert_eq!(centred(1.25, true), 1.25);
    }
}
