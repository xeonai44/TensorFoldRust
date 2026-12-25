//! Muse Spark Open's checkpoint facts (text model) and a rank's EXL3 cuts, as
//! exllamav3's muse_spark reads them.
//!
//! Port of `zig/src/families/muse_spark/config.zig` (316 lines).

use serde_json::{Map, Value};

pub const MODEL_TYPE: &str = "muse_spark";
pub const TEXT_TYPE: &str = "muse_spark_text";
pub const MAX_LAYERS: usize = 64;
/// The tensors' prefix in the pack: the text model of the multimodal checkpoint.
pub const PREFIX: &str = "model.language_model.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    NotMuseSpark,
    NotExl3,
    NotMul1,
    MissingField,
    Unsupported,
    UnsupportedActivation,
    UnsupportedRouting,
    UnsupportedRope,
    TooManyLayers,
    HeadDim,
    GroupSize,
    LayerPattern,
    DenseMlp,
    MuseSparkRequiresSm121,
    MuseSparkRequiresTwoRanks,
    HeadsSplit,
    WidthSplit,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConfigError::NotMuseSpark => "NotMuseSpark",
            ConfigError::NotExl3 => "NotExl3",
            ConfigError::NotMul1 => "NotMul1",
            ConfigError::MissingField => "MissingField",
            ConfigError::Unsupported => "Unsupported",
            ConfigError::UnsupportedActivation => "UnsupportedActivation",
            ConfigError::UnsupportedRouting => "UnsupportedRouting",
            ConfigError::UnsupportedRope => "UnsupportedRope",
            ConfigError::TooManyLayers => "TooManyLayers",
            ConfigError::HeadDim => "HeadDim",
            ConfigError::GroupSize => "GroupSize",
            ConfigError::LayerPattern => "LayerPattern",
            ConfigError::DenseMlp => "DenseMlp",
            ConfigError::MuseSparkRequiresSm121 => "MuseSparkRequiresSm121",
            ConfigError::MuseSparkRequiresTwoRanks => "MuseSparkRequiresTwoRanks",
            ConfigError::HeadsSplit => "HeadsSplit",
            ConfigError::WidthSplit => "WidthSplit",
        })
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Past keys a sliding row sees: `sliding_window - 1` (the reference mask counts the row itself).
    pub window: usize,
    /// Full attention, else sliding.
    pub full: [bool; MAX_LAYERS],
    /// RoPE theta of the layer, 0 = NoPE.
    pub theta: [f64; MAX_LAYERS],
    /// `moe_hidden_size`: the experts' model width (4096).
    pub latent: usize,
    /// `moe_intermediate_size`: an expert's width; a rank's under TP.
    pub width: usize,
    pub experts: usize,
    pub top_k: usize,
    /// Real tokens; the head's rows are padded to a multiple of 128.
    pub vocab: usize,
    /// `rms_norm_eps`: input, pre-ffn, pre-expert, qk, o and final norms.
    pub eps: f64,
    /// `post_norm_eps`: post-attention, post-ffn and post-expert norms.
    pub post_eps: f64,
    /// `qk_scale_factor`: folds into the softmax scale.
    pub qk_scale: f64,
    /// `output_multiplier`: router logits and head pre-scale.
    pub out_mult: f64,
    /// `final_logit_softcapping`, 0 = none.
    pub softcap: f64,
    /// `residual_gate_temperature`.
    pub gate_temp: f64,
    /// `routed_scaling_factor`.
    pub route_scale: f64,
    pub eos: [u32; 4],
    pub eos_len: usize,
}

impl Config {
    /// Upstream: `config.zig:53  isEos`.
    #[must_use]
    pub fn is_eos(&self, t: u32) -> bool {
        self.eos[..self.eos_len].contains(&t)
    }

    /// Upstream: `config.zig:56  rope`.
    #[must_use]
    pub fn rope(&self, i: usize) -> bool {
        self.theta[i] != 0.0
    }

    /// The softmax scale: `qk_scale_factor * head_dim ** -0.5`, as a Python float.
    ///
    /// Upstream: `config.zig:60  smScale`.
    #[must_use]
    pub fn sm_scale(&self) -> f64 {
        self.qk_scale * (self.head_dim as f64).powf(-0.5)
    }

    /// config.json (+ generation_config.json's EOS ids); refuses every variant
    /// the forward does not wire.
    ///
    /// Upstream: `config.zig:65  Config.parse`.
    ///
    /// # Errors
    /// [`ConfigError`] naming the refusal.
    pub fn parse(
        config_json: &str,
        generation_json: Option<&str>,
    ) -> Result<Config, ConfigError> {
        let parsed: Value =
            serde_json::from_str(config_json).map_err(|_| ConfigError::MissingField)?;
        let top = parsed.as_object().ok_or(ConfigError::MissingField)?;
        if str_of(top, "model_type").unwrap_or("") != MODEL_TYPE {
            return Err(ConfigError::NotMuseSpark);
        }
        let Some(q) = top.get("quantization_config").and_then(Value::as_object) else {
            return Err(ConfigError::NotExl3);
        };
        if str_of(q, "quant_method").unwrap_or("") != "exl3" {
            return Err(ConfigError::NotExl3);
        }
        if str_of(q, "codebook").unwrap_or("mul1") != "mul1" {
            return Err(ConfigError::NotMul1);
        }
        let Some(o) = top.get("text_config").and_then(Value::as_object) else {
            return Err(ConfigError::MissingField);
        };
        if str_of(o, "model_type").unwrap_or(TEXT_TYPE) != TEXT_TYPE {
            return Err(ConfigError::NotMuseSpark);
        }
        if boolean(o, "attention_bias") || boolean(o, "tie_word_embeddings") {
            return Err(ConfigError::Unsupported);
        }
        if str_of(o, "hidden_act").unwrap_or("silu") != "silu" {
            return Err(ConfigError::UnsupportedActivation);
        }
        if int(o, "num_shared_experts").unwrap_or(0) != 0 {
            return Err(ConfigError::UnsupportedRouting);
        }
        if let Some(Value::Object(rp)) = o.get("rope_parameters") {
            if str_of(rp, "rope_type").unwrap_or("default") != "default" {
                return Err(ConfigError::UnsupportedRope);
            }
        }
        let layers = need(o, "num_hidden_layers")?;
        let hidden = need(o, "hidden_size")?;
        let heads = need(o, "num_attention_heads")?;
        let kv_heads = need(o, "num_key_value_heads")?;
        let head_dim = need(o, "head_dim")?;
        let window = need(o, "sliding_window")?
            .checked_sub(1)
            .ok_or(ConfigError::MissingField)?;
        let latent = need(o, "moe_hidden_size")?;
        let width = need(o, "moe_intermediate_size")?;
        let experts = need(o, "num_local_experts")?;
        let top_k = need(o, "num_experts_per_tok")?;
        let vocab = need(o, "vocab_size")?;
        let eps = num_need(o, "rms_norm_eps")?;
        let post_eps = match o.get("post_norm_eps") {
            Some(v) => num(v),
            None => num_need(o, "rms_norm_eps")?,
        };
        let qk_scale = match o.get("qk_scale_factor") {
            Some(v) => num(v),
            None => 1.0,
        };
        let out_mult = match o.get("output_multiplier") {
            Some(v) => num(v),
            None => 1.0,
        };
        let softcap = match o.get("final_logit_softcapping") {
            Some(v) => num(v),
            None => 0.0,
        };
        let gate_temp = num_need(o, "residual_gate_temperature")?;
        let route_scale = match o.get("routed_scaling_factor") {
            Some(v) => num(v),
            None => 1.0,
        };
        let mut c = Config {
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            window,
            full: [false; MAX_LAYERS],
            theta: [0.0; MAX_LAYERS],
            latent,
            width,
            experts,
            top_k,
            vocab,
            eps,
            post_eps,
            qk_scale,
            out_mult,
            softcap,
            gate_temp,
            route_scale,
            eos: [0; 4],
            eos_len: 0,
        };
        if c.layers > MAX_LAYERS {
            return Err(ConfigError::TooManyLayers);
        }
        if c.head_dim != 64 {
            return Err(ConfigError::HeadDim);
        }
        if c.heads % c.kv_heads != 0 || c.heads / c.kv_heads != 8 {
            return Err(ConfigError::GroupSize);
        }
        if c.top_k > 32 || c.experts > 1024 {
            return Err(ConfigError::UnsupportedRouting);
        }
        let types = o
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or(ConfigError::MissingField)?;
        if types.len() != c.layers {
            return Err(ConfigError::LayerPattern);
        }
        if let Some(Value::Array(m)) = o.get("mlp_layer_types") {
            for t in m {
                if t.as_str() != Some("sparse") {
                    return Err(ConfigError::DenseMlp);
                }
            }
        }
        let mut default_theta = 500_000.0f64;
        if let Some(Value::Object(rp)) = o.get("rope_parameters") {
            if let Some(v) = rp.get("rope_theta") {
                default_theta = num(v);
            }
        }
        let thetas: Option<&Vec<Value>> = match o.get("layer_rope_theta") {
            Some(Value::Array(a)) => Some(a),
            _ => None,
        };
        if thetas.is_some_and(|t| t.len() != c.layers) {
            return Err(ConfigError::LayerPattern);
        }
        for (i, t) in types.iter().enumerate() {
            match t.as_str() {
                Some("full_attention") => c.full[i] = true,
                Some("sliding_attention") => {}
                _ => return Err(ConfigError::LayerPattern),
            }
            c.theta[i] = match thetas {
                Some(th) => num(&th[i]),
                None => default_theta,
            };
        }
        if let Some(v) = o.get("eos_token_id") {
            c.add_eos(v);
        }
        if let Some(g) = generation_json {
            let gp: Value = serde_json::from_str(g).map_err(|_| ConfigError::MissingField)?;
            if let Value::Object(go) = &gp {
                if let Some(v) = go.get("eos_token_id") {
                    c.add_eos(v);
                }
            }
        }
        Ok(c)
    }

    fn add_eos(&mut self, v: &Value) {
        match v {
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    if let Ok(t) = u32::try_from(i) {
                        self.push_eos(t);
                    }
                }
            }
            Value::Array(a) => {
                for x in a {
                    if let Some(i) = x.as_i64() {
                        if let Ok(t) = u32::try_from(i) {
                            self.push_eos(t);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn push_eos(&mut self, t: u32) {
        if self.is_eos(t) || self.eos_len == self.eos.len() {
            return;
        }
        self.eos[self.eos_len] = t;
        self.eos_len += 1;
    }

    /// A rank's view at two ranks (as `admit`): heads, KV heads and the expert
    /// width split; the latent stays whole.
    ///
    /// Upstream: `config.zig:175  pub fn rankView`.
    ///
    /// # Errors
    /// [`ConfigError`] when the shape does not split evenly at two ranks.
    pub fn rank_view(&self, world: usize) -> Result<Config, ConfigError> {
        if world != 2 {
            return Err(ConfigError::MuseSparkRequiresTwoRanks);
        }
        if self.heads % world != 0 || self.kv_heads % world != 0 {
            return Err(ConfigError::HeadsSplit);
        }
        if self.width % (128 * world) != 0 || self.latent % (128 * world) != 0 {
            return Err(ConfigError::WidthSplit);
        }
        if (self.heads / world) * self.head_dim % 128 != 0
            || (self.kv_heads / world) * self.head_dim % 128 != 0
        {
            return Err(ConfigError::HeadsSplit);
        }
        let mut r = self.clone();
        r.heads = self.heads / world;
        r.kv_heads = self.kv_heads / world;
        r.width = self.width / world;
        Ok(r)
    }
}

/// Muse Spark is served only as it was gated: on GB10 (sm_121), at two TP ranks.
///
/// Upstream: `config.zig:191  pub fn admit`.
///
/// # Errors
/// [`ConfigError::MuseSparkRequiresSm121`] or [`ConfigError::MuseSparkRequiresTwoRanks`].
pub fn admit(sm: u32, world: usize) -> Result<(), ConfigError> {
    if sm != 121 {
        return Err(ConfigError::MuseSparkRequiresSm121);
    }
    if world != 2 {
        return Err(ConfigError::MuseSparkRequiresTwoRanks);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Whole,
    N,
    K,
}

/// One EXL3 matrix a rank loads: its tensors' prefix and the cut: outputs (`n`)
/// or inputs (`k`).
///
/// Upstream: `config.zig:199  pub const Cut`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub prefix: String,
    pub axis: Axis,
    pub lo: usize,
    pub hi: usize,
}

/// The layer's matrices in load order: q, k, v, gate, o, pre_expert,
/// post_expert, then (gate, up, down) per expert.
pub const ATTN_MATS: usize = 5;
pub const LATENT_MATS: usize = 2;

/// Every EXL3 matrix of layer `i` a rank loads, by heads, latent halves and
/// expert width.
///
/// Upstream: `config.zig:214  pub fn layerCuts`.
#[must_use]
pub fn layer_cuts(full: &Config, i: usize, rank: usize, world: usize) -> Vec<Cut> {
    let hq = full.heads / world * full.head_dim;
    let hk = full.kv_heads / world * full.head_dim;
    let lat = full.latent / world;
    let wid = full.width / world;
    let r = rank;
    let mut out = Vec::new();
    let mut one = |fmt: String, axis: Axis, lo: usize, hi: usize, w: usize| {
        out.push(Cut {
            prefix: fmt,
            axis: if w == 1 { Axis::Whole } else { axis },
            lo,
            hi,
        });
    };
    one(
        format!("{PREFIX}layers.{i}.self_attn.q_proj"),
        Axis::N,
        r * hq,
        (r + 1) * hq,
        world,
    );
    one(
        format!("{PREFIX}layers.{i}.self_attn.k_proj"),
        Axis::N,
        r * hk,
        (r + 1) * hk,
        world,
    );
    one(
        format!("{PREFIX}layers.{i}.self_attn.v_proj"),
        Axis::N,
        r * hk,
        (r + 1) * hk,
        world,
    );
    one(
        format!("{PREFIX}layers.{i}.self_attn.gate_proj"),
        Axis::N,
        r * hq,
        (r + 1) * hq,
        world,
    );
    one(
        format!("{PREFIX}layers.{i}.self_attn.o_proj"),
        Axis::K,
        r * hq,
        (r + 1) * hq,
        world,
    );
    one(
        format!("{PREFIX}layers.{i}.mlp.pre_expert_proj"),
        Axis::N,
        r * lat,
        (r + 1) * lat,
        world,
    );
    one(
        format!("{PREFIX}layers.{i}.mlp.post_expert_proj"),
        Axis::K,
        r * lat,
        (r + 1) * lat,
        world,
    );
    for e in 0..full.experts {
        one(
            format!("{PREFIX}layers.{i}.mlp.experts.{e}.gate_proj"),
            Axis::N,
            r * wid,
            (r + 1) * wid,
            world,
        );
        one(
            format!("{PREFIX}layers.{i}.mlp.experts.{e}.up_proj"),
            Axis::N,
            r * wid,
            (r + 1) * wid,
            world,
        );
        one(
            format!("{PREFIX}layers.{i}.mlp.experts.{e}.down_proj"),
            Axis::K,
            r * wid,
            (r + 1) * wid,
            world,
        );
    }
    out
}

/// lm_head's rows of a rank in 128-row blocks of the padded head (1579 blocks:
/// 790 + 789 at TP=2).
///
/// Upstream: `config.zig:250  pub fn headCut`.
#[must_use]
pub fn head_cut(n: usize, rank: usize, world: usize) -> Cut {
    if world == 1 {
        return Cut {
            prefix: "lm_head".to_string(),
            axis: Axis::Whole,
            lo: 0,
            hi: n,
        };
    }
    let blocks = n / 128;
    let first = blocks.div_ceil(2);
    let lo = if rank == 0 { 0 } else { first * 128 };
    let hi = if rank == 0 { first * 128 } else { n };
    Cut {
        prefix: "lm_head".to_string(),
        axis: Axis::N,
        lo,
        hi,
    }
}

/// Columns a rank's head slice occupies in the gather buffer: the widest rank's.
///
/// Upstream: `config.zig:261  pub fn headStride`.
#[must_use]
pub fn head_stride(n: usize, world: usize) -> usize {
    if world == 1 {
        n
    } else {
        (n / 128).div_ceil(2) * 128
    }
}

fn str_of<'a>(o: &'a Map<String, Value>, k: &str) -> Option<&'a str> {
    o.get(k).and_then(Value::as_str)
}

fn int(o: &Map<String, Value>, k: &str) -> Option<usize> {
    o.get(k).and_then(Value::as_u64).map(|v| v as usize)
}

fn need(o: &Map<String, Value>, k: &str) -> Result<usize, ConfigError> {
    int(o, k).ok_or(ConfigError::MissingField)
}

fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn num_need(o: &Map<String, Value>, k: &str) -> Result<f64, ConfigError> {
    Ok(num(o.get(k).ok_or(ConfigError::MissingField)?))
}

fn boolean(o: &Map<String, Value>, k: &str) -> bool {
    o.get(k).and_then(Value::as_bool).unwrap_or(false)
}

// The fields Config.parse reads, as the 2-layer dry-run pack's config.json has
// them (text_config of Muse Spark Open).
pub const FIXTURE: &str = r#"{"model_type": "muse_spark", "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 2.04},
 "text_config": {"attention_bias": false, "eos_token_id": 200001, "final_logit_softcapping": 20.0, "head_dim": 64,
 "hidden_act": "silu", "hidden_size": 8192, "intermediate_size": 16384, "layer_rope_theta": [500000.0, 0],
 "layer_types": ["sliding_attention", "full_attention"], "mlp_layer_types": ["sparse", "sparse"],
 "model_type": "muse_spark_text", "moe_hidden_size": 4096, "moe_intermediate_size": 4096,
 "num_attention_heads": 128, "num_experts_per_tok": 8, "num_hidden_layers": 2, "num_key_value_heads": 16,
 "num_local_experts": 256, "num_shared_experts": 0, "output_multiplier": 0.17677669529663687, "post_norm_eps": 1e-08,
 "qk_scale_factor": 5.4730064863875, "residual_gate_temperature": 0.3, "rms_norm_eps": 1e-05,
 "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "routed_scaling_factor": 1.0,
 "sliding_window": 2048, "tie_word_embeddings": false, "vocab_size": 202048}}"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `config.zig:245  test "Config.parse reads the 2-layer pack as exllamav3's MuseSparkConfig does"`.
    #[test]
    fn config_parse_reads_the_2_layer_pack_as_exllamav3s_musesparkconfig_does() {
        let c = Config::parse(FIXTURE, Some("{\"eos_token_id\": [200001, 200007]}")).unwrap();
        assert_eq!(c.layers, 2);
        assert_eq!(c.window, 2047);
        assert!(!c.full[0] && c.full[1]);
        assert!(c.rope(0) && !c.rope(1));
        assert_eq!(c.theta[0], 500_000.0);
        assert_eq!(c.post_eps, 1e-8);
        assert_eq!(&c.eos[..c.eos_len], &[200001, 200007]);
        let rel = ((c.sm_scale() - 5.4730064863875 / 8.0) / (5.4730064863875 / 8.0)).abs();
        assert!(rel < 1e-15);
        let r = c.rank_view(2).unwrap();
        assert_eq!(r.heads, 64);
        assert_eq!(r.kv_heads, 8);
        assert_eq!(r.width, 2048);
        assert_eq!(r.latent, 4096);
    }

    /// Upstream: `config.zig:262  test "Muse Spark is admitted on GB10 (sm_121) at two TP ranks only"`.
    #[test]
    fn muse_spark_is_admitted_on_gb10_sm_121_at_two_tp_ranks_only() {
        admit(121, 2).unwrap();
        assert_eq!(admit(120, 2), Err(ConfigError::MuseSparkRequiresSm121));
        assert_eq!(admit(90, 2), Err(ConfigError::MuseSparkRequiresSm121));
        assert_eq!(admit(121, 1), Err(ConfigError::MuseSparkRequiresTwoRanks));
        assert_eq!(admit(121, 4), Err(ConfigError::MuseSparkRequiresTwoRanks));
        let c = Config::parse(FIXTURE, None).unwrap();
        assert_eq!(c.rank_view(1), Err(ConfigError::MuseSparkRequiresTwoRanks));
    }

    /// Upstream: `config.zig:272  test "Config.parse refuses what the forward does not wire"`.
    #[test]
    fn config_parse_refuses_what_the_forward_does_not_wire() {
        let bad = [
            ("\"num_shared_experts\": 0", "\"num_shared_experts\": 1"),
            ("\"attention_bias\": false", "\"attention_bias\": true"),
            (
                "\"mlp_layer_types\": [\"sparse\", \"sparse\"]",
                "\"mlp_layer_types\": [\"dense\", \"sparse\"]",
            ),
            ("\"head_dim\": 64", "\"head_dim\": 128"),
            ("\"quant_method\": \"exl3\"", "\"quant_method\": \"fp8\""),
        ];
        for (from, to) in bad {
            assert!(FIXTURE.contains(from));
            let t = FIXTURE.replace(from, to);
            assert!(Config::parse(&t, None).is_err());
        }
    }

    /// Upstream: `config.zig:288  test "rank cuts"`.
    #[test]
    fn rank_cuts() {
        let c = Config::parse(FIXTURE, None).unwrap();
        let cuts = layer_cuts(&c, 1, 1, 2);
        assert_eq!(cuts.len(), ATTN_MATS + LATENT_MATS + 3 * 256);
        assert_eq!(
            cuts[0].prefix,
            "model.language_model.layers.1.self_attn.q_proj"
        );
        assert_eq!(cuts[0].lo, 64 * 64); // q: heads 64..127
        assert_eq!(cuts[1].lo, 8 * 64); // k: KV heads 8..15
        assert_eq!(cuts[1].hi, 16 * 64);
        assert_eq!(cuts[4].axis, Axis::K); // o: input columns of its heads
        assert_eq!(cuts[5].lo, 2048); // pre_expert_proj: latent outputs 2048..4095
        assert_eq!(cuts[6].axis, Axis::K); // post_expert_proj: latent inputs
        assert_eq!(cuts[7].lo, 2048); // expert width 4096 / 2
        assert_eq!(
            cuts[cuts.len() - 1].prefix,
            "model.language_model.layers.1.mlp.experts.255.down_proj"
        );
        let whole = layer_cuts(&c, 0, 0, 1);
        assert_eq!(whole[0].axis, Axis::Whole);
        let h0 = head_cut(202112, 0, 2);
        let h1 = head_cut(202112, 1, 2);
        assert_eq!(h0.hi, 101120);
        assert_eq!(h1.lo, 101120);
        assert_eq!(h1.hi, 202112);
        assert_eq!(head_stride(202112, 2), 101120);
    }
}
