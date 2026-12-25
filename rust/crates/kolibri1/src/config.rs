//! Kolibri-1's dimensions from config.json, and the layouts this engine refuses
//! (FP8 128 x 128, sigmoid routing).
//!
//! Port of `zig/src/families/kolibri1/config.zig` (401 lines).

use serde_json::{Map, Value};
use tensorfold_core::rope_config;
use tensorfold_core::tokenizer::eos;

use crate::config_v11;

pub const MAX_LAYERS: usize = 64;
pub const MAX_EOS: usize = 4;
pub const EOS_BUFFER: usize = 4;

/// Kolibri 1.1's `index_*` fields as config.json states them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index {
    /// `index_layers`.
    pub owners: [bool; MAX_LAYERS],
    pub topk: usize,
    pub local: usize,
    pub sink: usize,
    /// `index_pool_size`.
    pub pool: usize,
    pub compression: usize,
    /// `index_num_heads`.
    pub heads: usize,
}

impl Default for Index {
    fn default() -> Index {
        Index {
            owners: [false; MAX_LAYERS],
            topk: 0,
            local: 0,
            sink: 0,
            pool: 0,
            compression: 0,
            heads: 0,
        }
    }
}

/// Why a check refused the checkpoint, kept for the caller's log line (tests
/// read it instead).
///
/// Upstream: `config.zig:27  pub const Why`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Keep the reason, cut short if it is long.
    ///
    /// Upstream: `config.zig:32  pub fn set`.
    pub fn set(&mut self, msg: impl Into<String>) {
        let s = msg.into();
        let mut end = s.len().min(320);
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        self.text = s[..end].to_string();
    }

    /// Upstream: `config.zig:38  pub fn text`.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    /// Routed; the shared expert comes after them.
    pub experts: usize,
    pub top_k: usize,
    pub moe_width: usize,
    pub shared_width: usize,
    /// Sliding layers attend to this many keys back, the row's own included.
    pub window: usize,
    /// Full attention takes no positions; sliding layers take RoPE.
    pub full: [bool; MAX_LAYERS],
    pub rope_theta: f32,
    pub eps: f32,
    pub eos: [u32; MAX_EOS],
    pub eos_count: usize,
    /// Kolibri 1.1 (`kolibri1_1`, config_v11.zig): dense MLP layers, layers
    /// reading another's K and V, a context cap.
    pub v11: bool,
    /// `mlp_only_layers`: a SwiGLU MLP `dense_width` wide, no router.
    pub dense: [bool; MAX_LAYERS],
    pub dense_width: usize,
    /// `kv_source_layers`: reads that layer's cache, no k/v of its own.
    pub kv_from: [Option<u8>; MAX_LAYERS],
    /// 0: none; 1.1: index_pool_size, the keys one scoring stage covers.
    pub max_context: usize,
    // 1.1's indexer fields (`index_*`); sparse.zig turns them into core's policy and roles.
    pub index: Index,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            layers: 0,
            hidden: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            vocab: 0,
            experts: 0,
            top_k: 0,
            moe_width: 0,
            shared_width: 0,
            window: 0,
            full: [false; MAX_LAYERS],
            rope_theta: 10000.0,
            eps: 1e-6,
            eos: [0; MAX_EOS],
            eos_count: 0,
            v11: false,
            dense: [false; MAX_LAYERS],
            dense_width: 0,
            kv_from: [None; MAX_LAYERS],
            max_context: 0,
            index: Index::default(),
        }
    }
}

impl Config {
    /// Upstream: `config.zig:71  pub fn qkvDim`.
    #[must_use]
    pub fn qkv_dim(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.head_dim
    }

    /// Activation columns a row takes: its routed and shared experts side by
    /// side, or a dense layer's MLP if wider.
    ///
    /// Upstream: `config.zig:76  pub fn actWidth`.
    #[must_use]
    pub fn act_width(&self) -> usize {
        let mut dense: usize = 0;
        for &d in &self.dense[..self.layers] {
            if d {
                dense = self.dense_width;
            }
        }
        ((self.top_k + 1) * self.moe_width).max(dense)
    }

    /// Upstream: `config.zig:86  pub fn fullCount`.
    #[must_use]
    pub fn full_count(&self) -> usize {
        self.full[..self.layers].iter().filter(|&&f| f).count()
    }

    /// Upstream: `config.zig:93  pub fn isEos`.
    #[must_use]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    /// End tokens from generation_config.json's text, after config.json's own:
    /// replies end on either.
    ///
    /// Upstream: `config.zig:99  pub fn addEos`.
    ///
    /// # Errors
    /// `BadEos` or `TooManyEos`.
    pub fn add_eos(&mut self, generation: &str) -> Result<(), ConfigError> {
        let parsed: Value = serde_json::from_str(generation).map_err(|_| ConfigError::BadEos)?;
        if !parsed.is_object() {
            return Err(ConfigError::BadEos);
        }
        let ids = eos::merge(&self.eos[..self.eos_count], &parsed, self.vocab)
            .map_err(|_| ConfigError::BadEos)?;
        set_eos(self, &ids)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadConfig,
    NotKolibri1,
    UnsupportedQuantization,
    VisionTower,
    UnsupportedRouting,
    UnsupportedActivation,
    UnsupportedLayer,
    UnsupportedShapes,
    UnsupportedRope,
    BadEos,
    TooManyEos,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ConfigError {}

fn int(obj: &Map<String, Value>, key: &str, why: &mut Why) -> Result<usize, ConfigError> {
    let Some(v) = obj.get(key) else {
        why.set(format!("config.json has no {key}"));
        return Err(ConfigError::BadConfig);
    };
    match v.as_i64() {
        Some(i) if i > 0 => Ok(i as usize),
        _ => {
            why.set(format!("config.json's {key} is not a positive integer"));
            Err(ConfigError::BadConfig)
        }
    }
}

fn number(v: &Value) -> Result<f64, ConfigError> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(ConfigError::BadConfig),
        _ => Err(ConfigError::BadConfig),
    }
}

/// Publish validated ids only when the family's fixed storage can hold the
/// complete set.
fn set_eos(c: &mut Config, ids: &[u32]) -> Result<(), ConfigError> {
    if ids.len() > MAX_EOS {
        return Err(ConfigError::TooManyEos);
    }
    c.eos[..ids.len()].copy_from_slice(ids);
    c.eos_count = ids.len();
    Ok(())
}

/// config.json's text; a refusal's reason goes to `why`.
///
/// Upstream: `config.zig:156  pub fn parse`.
///
/// # Errors
/// [`ConfigError`] with `why` filled.
pub fn parse(text: &str, why: &mut Why) -> Result<Config, ConfigError> {
    let parsed: Value = serde_json::from_str(text).map_err(|_| ConfigError::BadConfig)?;
    let Some(o) = parsed.as_object() else {
        return Err(ConfigError::BadConfig);
    };
    let Some(mt) = o.get("model_type") else {
        return Err(ConfigError::BadConfig);
    };
    let v11 = mt.as_str() == Some("kolibri1_1");
    if !(v11 || mt.as_str() == Some("kolibri1")) {
        why.set(format!(
            "model_type {mt} is not kolibri1 or kolibri1_1"
        ));
        return Err(ConfigError::NotKolibri1);
    }
    let q = o.get("quantization_config").and_then(Value::as_object);
    let fp8 = q
        .and_then(|m| m.get("quant_method"))
        .and_then(Value::as_str)
        == Some("fp8");
    let blocks = q.and_then(|m| m.get("weight_block_size")).is_some_and(|x| {
        x.as_array().is_some_and(|a| {
            a.len() == 2 && a[0].as_i64() == Some(128) && a[1].as_i64() == Some(128)
        })
    });
    if !fp8 || !blocks {
        why.set(
            "Kolibri-1 on CUDA reads its block-FP8 checkpoint (128 x 128 blocks, fp32 scales)",
        );
        return Err(ConfigError::UnsupportedQuantization);
    }
    if o.contains_key("vision_config") {
        why.set(
            "config.json declares a vision tower, and Kolibri-1 on CUDA has no image input yet",
        );
        return Err(ConfigError::VisionTower);
    }
    if let Some(v) = o.get("norm_topk_prob") {
        if v.as_bool() == Some(true) {
            why.set(
                "Kolibri-1 routes by unnormalised sigmoid weights; norm_topk_prob is not supported",
            );
            return Err(ConfigError::UnsupportedRouting);
        }
    }
    if let Some(v) = o.get("hidden_act") {
        if v.as_str() != Some("silu") {
            why.set(format!(
                "hidden_act {v}: Kolibri-1 on CUDA runs silu-gated MLPs"
            ));
            return Err(ConfigError::UnsupportedActivation);
        }
    }
    // "dynamic": activations stay bf16 here (W8A16), where the reference rounds
    // them to FP8 per block as it runs
    if let Some(v) = q.and_then(|m| m.get("activation_scheme")) {
        if v.as_str() != Some("dynamic") {
            why.set(format!(
                "activation_scheme {v}: Kolibri-1 on CUDA reads no activation scales (dynamic only)"
            ));
            return Err(ConfigError::UnsupportedQuantization);
        }
    }
    if let Some(v) = o.get("use_sliding_window") {
        if v.as_bool() != Some(true) {
            why.set(format!(
                "use_sliding_window {v}: Kolibri-1 on CUDA keeps its sliding layers' window"
            ));
            return Err(ConfigError::UnsupportedLayer);
        }
    }
    let mut c = Config {
        layers: int(o, "num_hidden_layers", why)?,
        hidden: int(o, "hidden_size", why)?,
        heads: int(o, "num_attention_heads", why)?,
        kv_heads: int(o, "num_key_value_heads", why)?,
        head_dim: int(o, "head_dim", why)?,
        vocab: int(o, "vocab_size", why)?,
        experts: int(o, "num_experts", why)?,
        top_k: int(o, "num_experts_per_tok", why)?,
        moe_width: int(o, "moe_intermediate_size", why)?,
        shared_width: int(o, "shared_expert_intermediate_size", why)?,
        window: int(o, "sliding_window", why)?,
        rope_theta: 10000.0,
        eps: number(o.get("rms_norm_eps").ok_or(ConfigError::BadConfig)?)? as f32,
        ..Config::default()
    };
    if c.layers > MAX_LAYERS {
        why.set(format!(
            "{} layers; this build holds at most {MAX_LAYERS}",
            c.layers
        ));
        return Err(ConfigError::BadConfig);
    }
    // rope_parameters.rope_theta wins over the top-level one, as transformers
    // reads them; a non-object is not read
    let rope = rope_config::params(o).ok().flatten();
    if let Some(v) = o.get("rope_theta") {
        c.rope_theta = number(v)? as f32;
    }
    if let Some(t) = rope_config::pick(rope, o, "rope_theta", rope_config::From::Params) {
        c.rope_theta = number(t)? as f32;
    }
    if let Some(key) = rope_config::scaled(o, rope) {
        why.set(format!(
            "config.json's {key} asks for scaled RoPE (YaRN); Kolibri-1 runs plain RoPE"
        ));
        return Err(ConfigError::UnsupportedRope);
    }
    let Some(types) = o.get("layer_types") else {
        why.set("config.json has no layer_types");
        return Err(ConfigError::BadConfig);
    };
    let Some(types) = types.as_array() else {
        why.set("config.json has no layer_types");
        return Err(ConfigError::BadConfig);
    };
    if types.len() != c.layers {
        why.set(format!(
            "layer_types does not name each of the {} layers",
            c.layers
        ));
        return Err(ConfigError::BadConfig);
    }
    for (i, t) in types.iter().enumerate() {
        if t.as_str() == Some(if v11 {
            "indexed_attention"
        } else {
            "full_attention"
        }) {
            c.full[i] = true;
        } else if t.as_str() != Some("sliding_attention") {
            why.set(format!(
                "layer {i} is {}; {} has {} and sliding_attention layers",
                t.as_str().unwrap_or("?"),
                mt.as_str().unwrap_or("?"),
                if v11 { "indexed_attention" } else { "full_attention" }
            ));
            return Err(ConfigError::UnsupportedLayer);
        }
    }
    if v11 {
        config_v11::extend(&mut c, o, why)?;
    } else if o.contains_key("kv_source_layers") || o.contains_key("mlp_only_layers") {
        why.set(
            "kv_source_layers and mlp_only_layers belong to kolibri1_1; this config says kolibri1",
        );
        return Err(ConfigError::BadConfig);
    } else {
        for key in o.keys() {
            if key.starts_with("index_") {
                why.set(format!(
                    "{key} belongs to kolibri1_1's indexed layers; this config says kolibri1"
                ));
                return Err(ConfigError::BadConfig);
            }
        }
    }
    let ids = eos::resolve(&parsed, &Value::Null, c.vocab)
        .map_err(|_| ConfigError::BadEos)?;
    set_eos(&mut c, &ids)?;
    Ok(c)
}

/// What the shared kernels take: head dim 128, query heads a key head in fours
/// up to 16, whole 128 blocks, one width.
///
/// Upstream: `config.zig:250  pub fn checkShapes`.
///
/// # Errors
/// [`ConfigError::UnsupportedShapes`] with `why` filled.
pub fn check_shapes(c: &Config, why: &mut Why) -> Result<(), ConfigError> {
    let group = if c.kv_heads > 0 && c.heads % c.kv_heads == 0 {
        c.heads / c.kv_heads
    } else {
        0
    };
    if c.head_dim != 128 || group == 0 || group % 4 != 0 || group > 16 {
        why.set(format!(
            "head dim {}, {} query heads over {} key heads: this engine takes head dim 128 and 4, 8, 12 or 16 query heads a key head",
            c.head_dim, c.heads, c.kv_heads
        ));
        return Err(ConfigError::UnsupportedShapes);
    }
    if c.hidden % 128 != 0 || c.moe_width % 128 != 0 || c.shared_width != c.moe_width {
        why.set(format!(
            "hidden {}, experts {} wide, shared expert {}: this engine takes whole 128 blocks and one expert width",
            c.hidden, c.moe_width, c.shared_width
        ));
        return Err(ConfigError::UnsupportedShapes);
    }
    if c.experts > 4096 || c.top_k == 0 || c.top_k + 1 > 64 || c.top_k > c.experts || c.window < 2 {
        why.set(format!(
            "{} experts, top {}, window {}: outside what the routing and window kernels take",
            c.experts, c.top_k, c.window
        ));
        return Err(ConfigError::UnsupportedShapes);
    }
    Ok(())
}

/// Kolibri-1's config.json at the pinned revision (every fifth layer full), its
/// long module list cut to two entries.
pub const PINNED: &str = r#"{"model_type": "kolibri1", "hidden_size": 2560, "num_hidden_layers": 50, "num_attention_heads": 48,
 "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-06, "vocab_size": 128000, "rope_theta": 10000.0,
 "num_experts": 384, "num_experts_per_tok": 6, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
 "norm_topk_prob": false, "sliding_window": 513, "eos_token_id": 127906,
 "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
  "full_attention"],
 "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
  "modules_to_not_convert": ["model.layers.0.mlp.gate", "model.layers.1.mlp.gate"]}}"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(text: &str, err: ConfigError, word: &str) {
        let mut why = Why::default();
        assert_eq!(parse(text, &mut why), Err(err));
        assert!(
            why.text().contains(word),
            "refusal \"{}\" does not name \"{word}\"",
            why.text()
        );
    }

    /// Upstream: `config.zig:301  test "parse the pinned config, its shapes and end tokens"`.
    #[test]
    fn parse_the_pinned_config_its_shapes_and_end_tokens() {
        let mut why = Why::default();
        let mut c = parse(PINNED, &mut why).unwrap();
        check_shapes(&c, &mut why).unwrap();
        assert_eq!(c.layers, 50);
        assert!(c.full[4] && c.full[49] && !c.full[0] && !c.full[48]);
        assert_eq!(c.qkv_dim(), 7168);
        assert_eq!(c.eps, 1e-6);
        assert!(c.is_eos(127906) && !c.is_eos(127901));
        c.add_eos("{\"eos_token_id\": [127906, 127901], \"top_k\": 128}")
            .unwrap();
        assert_eq!(c.eos_count, 2);
        assert!(c.is_eos(127901));
    }

    /// Upstream: `config.zig:315  test "refusals: not kolibri1, other quantization or activations, normalised routing, other layer kinds, too many layers"`.
    #[test]
    fn refusals_not_kolibri1_other_quantization_or_activations_normalised_routing_other_layer_kinds_too_many_layers()
    {
        let not = PINNED.replace("\"model_type\": \"kolibri1\"", "\"model_type\": \"qwen3_moe\"");
        refused(&not, ConfigError::NotKolibri1, "kolibri1");
        let blocks = PINNED.replace("[128, 128]", "[64, 64]");
        refused(&blocks, ConfigError::UnsupportedQuantization, "128 x 128");
        let method = PINNED.replace("\"quant_method\": \"fp8\"", "\"quant_method\": \"awq\"");
        refused(&method, ConfigError::UnsupportedQuantization, "FP8");
        let norm = PINNED.replace("\"norm_topk_prob\": false", "\"norm_topk_prob\": true");
        refused(&norm, ConfigError::UnsupportedRouting, "norm_topk_prob");
        let act = PINNED.replace(
            "\"norm_topk_prob\": false",
            "\"norm_topk_prob\": false, \"hidden_act\": \"gelu\"",
        );
        refused(&act, ConfigError::UnsupportedActivation, "hidden_act \"gelu\"");
        let static_ = PINNED.replace(
            "\"activation_scheme\": \"dynamic\"",
            "\"activation_scheme\": \"static\"",
        );
        refused(&static_, ConfigError::UnsupportedQuantization, "activation_scheme \"static\"");
        let nowin = PINNED.replace(
            "\"sliding_window\": 513",
            "\"sliding_window\": 513, \"use_sliding_window\": false",
        );
        refused(&nowin, ConfigError::UnsupportedLayer, "use_sliding_window false");
        let silu = PINNED.replace(
            "\"sliding_window\": 513",
            "\"sliding_window\": 513, \"use_sliding_window\": true, \"hidden_act\": \"silu\"",
        );
        let mut why = Why::default();
        parse(&silu, &mut why).unwrap();
        let layer = PINNED.replace("\"full_attention\"]", "\"linear_attention\"]");
        refused(&layer, ConfigError::UnsupportedLayer, "linear_attention");
        let tower = PINNED.replace(
            "\"model_type\": \"kolibri1\",",
            "\"model_type\": \"kolibri1\", \"vision_config\": {},",
        );
        refused(&tower, ConfigError::VisionTower, "vision tower");
        let short = PINNED.replace("\"num_hidden_layers\": 50", "\"num_hidden_layers\": 49");
        refused(&short, ConfigError::BadConfig, "49 layers");
    }

    /// Upstream: `config.zig:352  test "scaled RoPE is refused in either form; plain, default and null keep theta and head dim"`.
    #[test]
    fn scaled_rope_is_refused_in_either_form_plain_default_and_null_keep_theta_and_head_dim() {
        let theta = "\"rope_theta\": 10000.0,";
        let yarn = "{\"rope_type\": \"yarn\", \"rope_theta\": 10000.0, \"factor\": 4.0}";
        let params = PINNED.replace(theta, &format!("\"rope_parameters\": {yarn},"));
        refused(&params, ConfigError::UnsupportedRope, "rope_parameters.rope_type");
        let legacy = PINNED.replace(theta, &format!("{theta} \"rope_scaling\": {yarn},"));
        refused(&legacy, ConfigError::UnsupportedRope, "rope_scaling");
        let plain = PINNED.replace(
            theta,
            "\"rope_parameters\": {\"rope_type\": \"default\", \"rope_theta\": 10000.0}, \"rope_scaling\": null,",
        );
        for text in [PINNED, &plain] {
            let mut why = Why::default();
            let c = parse(text, &mut why).unwrap();
            assert_eq!(c.rope_theta, 10000.0);
            assert_eq!(c.head_dim, 128);
        }
    }

    /// Upstream: `config.zig:371  test "rope_parameters' theta wins, and other shapes are refused before any kernel runs"`.
    #[test]
    fn rope_parameters_theta_wins_and_other_shapes_are_refused_before_any_kernel_runs() {
        let rope = PINNED.replace(
            "\"rope_theta\": 10000.0",
            "\"rope_theta\": 10000.0, \"rope_parameters\": {\"rope_theta\": 5e5}",
        );
        let mut why = Why::default();
        let c = parse(&rope, &mut why).unwrap();
        assert_eq!(c.rope_theta, 5e5);
        check_shapes(&c, &mut why).unwrap();
        let narrow = Config {
            head_dim: 64,
            ..c.clone()
        };
        assert_eq!(check_shapes(&narrow, &mut why), Err(ConfigError::UnsupportedShapes));
        let odd = Config {
            kv_heads: 8,
            ..c.clone()
        };
        assert_eq!(check_shapes(&odd, &mut why), Err(ConfigError::UnsupportedShapes));
        let wide = Config {
            shared_width: 1024,
            ..c.clone()
        };
        assert_eq!(check_shapes(&wide, &mut why), Err(ConfigError::UnsupportedShapes));
    }

    /// Upstream: `config.zig:389  test "EOS policy: family EOS uses shared validation and failed merges leave the prior set intact"`.
    #[test]
    fn eos_policy_family_eos_uses_shared_validation_and_failed_merges_leave_the_prior_set_intact() {
        let mut why = Why::default();
        let mut c = parse(PINNED, &mut why).unwrap();
        for bad in [
            "{\"eos_token_id\":-1}",
            "{\"eos_token_id\":128000}",
            "{\"eos_token_id\":[127906,true]}",
            "null",
        ] {
            assert_eq!(c.add_eos(bad), Err(ConfigError::BadEos));
            assert_eq!(c.eos_count, 1);
            assert!(c.is_eos(127906) && !c.is_eos(127901));
        }
        c.add_eos("{\"eos_token_id\":[127906,null,127901]}").unwrap();
        assert_eq!(&c.eos[..c.eos_count], &[127906, 127901]);
        assert_eq!(
            c.add_eos("{\"eos_token_id\":[1,2,3,4,5]}"),
            Err(ConfigError::TooManyEos)
        );
        assert_eq!(&c.eos[..c.eos_count], &[127906, 127901]);
    }
}
