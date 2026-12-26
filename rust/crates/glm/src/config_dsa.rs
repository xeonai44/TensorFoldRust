//! Full GLM-5.3 (glm_moe_dsa) as the CUDA pieces' Config: glm_dsa's shape
//! and indexer pattern in Flash's fields.
//!
//! Port of `zig/src/families/glm/config_dsa.zig` (207 lines) with all five
//! upstream tests mirrored. The config.json parse (`of`, `parse`) and the
//! dsaConfig/textConfig test builders are here; the shard shares ride
//! [`crate::cuda_shard`].

use serde_json::Value;

use crate::config::{self, Config, MAX_LAYERS};
use crate::dsa_config;

/// Upstream: `config_dsa.zig:7  pub const model_type`.
pub const MODEL_TYPE: &str = "glm_moe_dsa";

/// Why [`of`] or [`parse`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigDsaError {
    BadConfig,
    NotGlmMoeDsa,
    UnsupportedRope,
    UnsupportedGlmShape,
    UnsupportedActivationDtype,
}

impl std::fmt::Display for ConfigDsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConfigDsaError::BadConfig => "BadConfig",
            ConfigDsaError::NotGlmMoeDsa => "NotGlmMoeDsa",
            ConfigDsaError::UnsupportedRope => "UnsupportedRope",
            ConfigDsaError::UnsupportedGlmShape => "UnsupportedGlmShape",
            ConfigDsaError::UnsupportedActivationDtype => "UnsupportedActivationDtype",
        })
    }
}

impl std::error::Error for ConfigDsaError {}

fn map_dsa(e: dsa_config::Error) -> ConfigDsaError {
    match e {
        dsa_config::Error::NotGlmMoeDsa => ConfigDsaError::NotGlmMoeDsa,
        dsa_config::Error::UnsupportedRope => ConfigDsaError::UnsupportedRope,
        dsa_config::Error::UnsupportedGlmShape | dsa_config::Error::BadSplit => {
            ConfigDsaError::UnsupportedGlmShape
        }
        dsa_config::Error::BadConfig | dsa_config::Error::Json => ConfigDsaError::BadConfig,
    }
}

/// The CUDA pieces' Config of either checkpoint: full GLM-5.3's by its
/// `model_type`, GLM-5.3-Flash's otherwise.
///
/// Upstream: `config_dsa.zig:11  pub fn of`.
///
/// # Errors
/// [`ConfigDsaError`] from either parser.
pub fn of(json: &str) -> Result<Config, ConfigDsaError> {
    let parsed: Value = serde_json::from_str(json).map_err(|_| ConfigDsaError::BadConfig)?;
    let t = parsed
        .as_object()
        .and_then(|o| o.get("model_type"));
    if t.and_then(Value::as_str) == Some(MODEL_TYPE) {
        return parse(json);
    }
    config::parse(json).map_err(|e| match e {
        config::ConfigError::UnsupportedActivationDtype => {
            ConfigDsaError::UnsupportedActivationDtype
        }
        config::ConfigError::NotGlm53Flash => ConfigDsaError::UnsupportedGlmShape,
        _ => ConfigDsaError::BadConfig,
    })
}

fn flag(
    o: &serde_json::Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, ConfigDsaError> {
    match o.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or(ConfigDsaError::UnsupportedGlmShape),
    }
}

/// config.json of a glm_moe_dsa checkpoint; glm_dsa refuses another shape,
/// smaller counts pass (synthetic checkpoints).
///
/// Upstream: `config_dsa.zig:25  pub fn parse`.
///
/// # Errors
/// [`ConfigDsaError`] for another model type, rope setting, activation
/// dtype or shape.
pub fn parse(json: &str) -> Result<Config, ConfigDsaError> {
    let d = dsa_config::parse(json).map_err(map_dsa)?;
    let parsed: Value = serde_json::from_str(json).map_err(|_| ConfigDsaError::BadConfig)?;
    let t = parsed.as_object().ok_or(ConfigDsaError::BadConfig)?;
    config::activation(t, t).map_err(|e| match e {
        config::ConfigError::UnsupportedActivationDtype => {
            ConfigDsaError::UnsupportedActivationDtype
        }
        _ => ConfigDsaError::BadConfig,
    })?;
    // interleaved rope pairs in the latent's and the indexer's roped dims
    // are what the kernels take
    if !flag(t, "rope_interleave", true)? || !flag(t, "indexer_rope_interleave", true)? {
        return Err(ConfigDsaError::UnsupportedRope);
    }
    if flag(t, "tie_word_embeddings", false)? {
        return Err(ConfigDsaError::UnsupportedGlmShape);
    }
    let shared_n = match t.get("n_shared_experts") {
        None => 1,
        Some(v) => match v.as_i64() {
            Some(n) if (1..=8).contains(&n) => n as u32,
            _ => return Err(ConfigDsaError::UnsupportedGlmShape),
        },
    };
    let mut c = Config {
        dsa: true,
        shares: 3, // TP=1 runs the three shares TP=3 runs, in one process
        hidden: d.hidden,
        layers: d.layers,
        run: d.layers,
        vocab: d.vocab,
        eps: d.eps,
        dense_layers: d.dense_layers,
        dense_inter: d.dense_inter,
        experts: d.experts,
        own: [0, d.experts],
        inter: [0, d.moe_inter],
        topk: d.topk,
        moe_inter: d.moe_inter,
        shared_inter: d.moe_inter * shared_n,
        routed_scale: d.routed_scale,
        norm_topk: flag(t, "norm_topk_prob", true)?,
        swiglu_limit: f32::INFINITY, // no clamp
        kda_heads: 0,
        mla_heads: d.heads,
        nope: d.nope,
        v_dim: d.v_dim,
        q_lora: d.q_lora,
        kv_lora: d.kv_lora,
        rope: d.rope,
        rope_theta: d.rope_theta,
        i_heads: d.i_heads,
        i_dim: d.i_dim,
        i_topk: d.i_topk,
        kpool: 1,
        hc: 1, // one residual stream: no hyper-connections
        sinkhorn: 0,
        mtp: d.mtp,
        eos: d.eos,
        eos_n: d.eos_n,
        mla: [false; MAX_LAYERS],
        shared: [false; MAX_LAYERS],
        ..Config::default()
    };
    if let Some(q) = config::quant_block(t) {
        if q.get("quant_method").and_then(Value::as_str) == Some("exl3") {
            c.head_unit = 128;
            c.exl3 = true;
            if q.get("codebook").and_then(Value::as_str) == Some("mul1") {
                c.exl3_mul1 = true;
            }
        }
    }
    for i in 0..(c.layers + c.mtp) as usize {
        c.mla[i] = true;
    }
    for i in 0..c.layers as usize {
        if !d.full[i] {
            c.shared[i] = true;
        }
    }
    let eos_in = c.eos[..c.eos_n as usize]
        .iter()
        .all(|&id| id < c.vocab);
    if c.dense_layers > c.layers
        || c.experts < c.topk
        || c.vocab % 128 != 0
        || !eos_in
        || c.mtp > 1
    {
        return Err(ConfigDsaError::UnsupportedGlmShape);
    }
    Ok(c)
}

/// Full GLM-5.3's config.json with the counts given: its widths, and its
/// indexers at 0-2 then every fourth from 6 (`config_dsa.zig:87  pub fn
/// dsaConfig`).
#[must_use]
pub fn dsa_config_json(layers: u32, dense: u32, experts: u32, vocab: u32) -> String {
    let mut types = String::new();
    for i in 0..layers {
        if i > 0 {
            types.push_str(", ");
        }
        let full = i < 3 || (i >= 6 && (i - 6) % 4 == 0);
        types.push_str(if full { "\"full\"" } else { "\"shared\"" });
    }
    format!(
        concat!(
            "{{\"model_type\": \"glm_moe_dsa\", \"hidden_size\": 6144, \"num_hidden_layers\": {0}, \"vocab_size\": {1},\n",
            "\"rms_norm_eps\": 1e-05, \"first_k_dense_replace\": {2}, \"intermediate_size\": 12288, \"n_routed_experts\": {3},\n",
            "\"num_experts_per_tok\": 8, \"moe_intermediate_size\": 2048, \"n_shared_experts\": 1, \"norm_topk_prob\": true,\n",
            "\"routed_scaling_factor\": 2.5, \"num_attention_heads\": 64, \"qk_nope_head_dim\": 192, \"qk_rope_head_dim\": 64,\n",
            "\"v_head_dim\": 256, \"q_lora_rank\": 2048, \"kv_lora_rank\": 512, \"index_n_heads\": 32, \"index_head_dim\": 128,\n",
            "\"index_topk\": 2048, \"num_nextn_predict_layers\": 1, \"n_group\": 1, \"topk_group\": 1, \"scoring_func\": \"sigmoid\",\n",
            "\"rope_interleave\": true, \"indexer_rope_interleave\": true, \"tie_word_embeddings\": false,\n",
            "\"rope_parameters\": {{\"rope_theta\": 8000000, \"rope_type\": \"default\"}}, \"eos_token_id\": [{4}],\n",
            "\"indexer_types\": [{5}], \"quantization_config\": {{\"quant_method\": \"exl3\", \"codebook\": \"mcg\", \"head_bits\": 16}}}}"
        ),
        layers,
        vocab,
        dense,
        experts,
        vocab - 2,
        types
    )
}

/// GLM-5.3-Flash's text_config with the counts given (the widths as the
/// checkpoint has them), for the tests (`config.zig:330  pub fn textConfig`).
#[must_use]
pub fn text_config_json(
    layers: u32,
    dense: u32,
    mla: &[u32],
    experts: u32,
    vocab: u32,
    hidden: u32,
) -> String {
    let list: Vec<String> = mla.iter().map(u32::to_string).collect();
    format!(
        concat!(
            "{{\"model_type\": \"glm5_next\", \"text_config\": {{\"hidden_size\": {0}, \"num_hidden_layers\": {1}, \"vocab_size\": {2},\n",
            "\"rms_norm_eps\": 1e-05, \"first_k_dense_replace\": {3}, \"intermediate_size\": 12288, \"n_routed_experts\": {4},\n",
            "\"num_experts_per_tok\": 8, \"moe_intermediate_size\": 2048, \"n_shared_experts\": 1, \"norm_topk_prob\": true,\n",
            "\"routed_scaling_factor\": 2.5, \"swiglu_limit\": 10.0, \"num_attention_heads\": 64, \"qk_nope_head_dim\": 256,\n",
            "\"v_head_dim\": 256, \"q_lora_rank\": 1536, \"kv_lora_rank\": 512, \"index_n_heads\": 32, \"index_head_dim\": 128,\n",
            "\"index_topk\": 2048, \"index_kpool\": 4, \"hc_mult\": 4, \"hc_eps\": 1e-06, \"hc_sinkhorn_iters\": 20,\n",
            "\"num_nextn_predict_layers\": 1, \"eos_token_id\": [{5}], \"linear_attn_config\": {{\"num_heads\": 64, \"head_dim\": 128,\n",
            "\"short_conv_kernel_size\": 4, \"gate_lower_bound\": -5.0, \"full_attn_layers\": [{6}]}}}}}}"
        ),
        hidden,
        layers,
        vocab,
        dense,
        experts,
        vocab - 2,
        list.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Kind;
    use crate::cuda_shard::{Share, Span};

    fn parse_ok(json: &str) -> Config {
        parse(json).unwrap()
    }

    #[test]
    fn full_glm_53s_config_json_every_layer_mla_576_wide_roped_rows_pools_of_1_21_indexed_layers_mtp() {
        // upstream config_dsa.zig:107
        let json = dsa_config_json(78, 3, 256, 154880);
        let c = parse_ok(&json);
        assert!(
            c.dsa && c.exl3 && c.head_unit == 128 && c.hc == 1 && c.kda_heads == 0
        );
        assert!(of(&json).unwrap().dsa);
        assert_eq!(576, c.latent_row());
        assert_eq!(2048, c.key_width());
        assert_eq!(79, c.count_kind(Kind::Mla) + 1); // countKind counts the backbone; the MTP layer is MLA too
        assert_eq!(Kind::Mla, c.kind(78));
        assert_eq!(0, c.count_kind(Kind::Kda));
        assert_eq!(8e6, c.rope_theta);
        assert_eq!(2048, c.shared_inter);
        assert_eq!(64 * 192 + 32 * 128, c.qr_proj());
        let mut indexed: u32 = 0;
        for i in 0..c.layers {
            indexed += u32::from(c.index_from(i) == i);
        }
        assert_eq!(21, indexed); // 0, 1, 2 and 6, 10, .., 74
        assert_eq!(2, c.index_from(5));
        assert_eq!(74, c.index_from(77));
        assert_eq!(78, c.index_from(78)); // the MTP layer runs its own
        assert_eq!(154878, c.eos[0]); // dsaConfig's: vocab - 2
    }

    #[test]
    fn a_synthetic_count_parses_glm_53_flashs_config_other_widths_and_tied_embeddings_do_not() {
        // upstream config_dsa.zig:130
        let small = dsa_config_json(4, 1, 16, 8192);
        let s = parse_ok(&small);
        assert_eq!(4, s.layers);
        assert_eq!(2, s.index_from(3));
        assert_eq!(Kind::Mla, s.kind(4));
        let wide = small.replace("\"hidden_size\": 6144", "\"hidden_size\": 4096");
        assert_eq!(parse(&wide), Err(ConfigDsaError::UnsupportedGlmShape));
        let tied = small.replace(
            "\"tie_word_embeddings\": false",
            "\"tie_word_embeddings\": true",
        );
        assert_eq!(parse(&tied), Err(ConfigDsaError::UnsupportedGlmShape));
        let halves = small.replace(
            "\"rope_interleave\": true",
            "\"rope_interleave\": false",
        );
        assert_eq!(parse(&halves), Err(ConfigDsaError::UnsupportedRope));
        let few = dsa_config_json(4, 1, 4, 8192);
        assert_eq!(parse(&few), Err(ConfigDsaError::UnsupportedGlmShape));
        let flash = text_config_json(2, 1, &[1], 16, 8192, 4096);
        assert_eq!(parse(&flash), Err(ConfigDsaError::NotGlmMoeDsa));
        assert!(!of(&flash).unwrap().dsa);
    }

    #[test]
    fn tensorfold_activation_dtype_bfloat16_parses_float32_refuses_by_name() {
        // upstream config_dsa.zig:156
        let small = dsa_config_json(4, 1, 16, 8192);
        let bf16 = small.replace(
            "{\"model_type\"",
            "{\"tensorfold_activation_dtype\": \"bfloat16\", \"model_type\"",
        );
        parse_ok(&bf16);
        let f32s = small.replace(
            "{\"model_type\"",
            "{\"tensorfold_activation_dtype\": \"float32\", \"model_type\"",
        );
        assert_eq!(
            parse(&f32s),
            Err(ConfigDsaError::UnsupportedActivationDtype)
        );
    }

    #[test]
    fn full_glm_53_at_tp3_no_kda_heads_22_21_21_dsa_heads_768_640_640_exl3_expert_rows_704_704_640_shared_rows() {
        // upstream config_dsa.zig:168
        let json = dsa_config_json(78, 3, 256, 154880);
        let c = parse_ok(&json);
        let mut heads: usize = 0;
        for r in 0..3 {
            let s = Share::of(&c, r, 3).unwrap();
            assert_eq!(0, s.kda.len());
            assert_eq!(4096, s.dense.len());
            assert_eq!(if r == 0 { 768 } else { 640 }, s.moe.len()); // layer 0's
            assert_eq!(if r == 2 { 640 } else { 704 }, s.shared.len());
            assert_eq!(if r == 0 { 404 } else { 403 } * 128, s.vocab.len());
            heads += s.mla.len();
        }
        assert_eq!(64, heads);
        assert_eq!(Span { lo: 0, hi: 22 }, Share::of(&c, 0, 3).unwrap().mla);
        assert_eq!([22u64, 64], Share::of(&c, 0, 3).unwrap().part(&c)); // its heads: experts take turns
    }

    #[test]
    fn full_glm_53_at_tp3_each_layers_expert_rows_tile_2048_once_the_768_row_part_moves_a_rank_a_layer() {
        // upstream config_dsa.zig:187
        let json = dsa_config_json(78, 3, 256, 154880);
        let c = parse_ok(&json);
        let mut rows = [0usize; 3];
        for i in c.dense_layers..c.layers + c.mtp {
            let mut lo: usize = 0;
            for p in 0..3usize {
                let r = (p + 3 - (i as usize % 3)) % 3;
                let cut = Share::of(&c, r, 3).unwrap().moe_at(&c, i as usize).unwrap();
                assert_eq!(lo, cut.lo);
                lo = cut.hi;
                rows[r] += cut.len();
            }
            assert_eq!(2048, lo);
        }
        assert_eq!(
            [
                26 * 768 + 50 * 640,
                25 * 768 + 51 * 640,
                25 * 768 + 51 * 640
            ],
            rows
        );
        assert_eq!(768, Share::of(&c, 2, 3).unwrap().moe_most(&c));
        let flash = Config::default();
        let sf = Share::of(&flash, 0, 3).unwrap();
        assert_eq!(sf.moe, sf.moe_at(&flash, 7).unwrap());
    }
}
