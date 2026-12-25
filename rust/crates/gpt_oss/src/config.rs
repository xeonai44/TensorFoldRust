//! gpt-oss config admission for host metadata; arithmetic details absent
//! from the checkpoint remain unqualified.
//!
//! Port of `zig/src/families/gpt_oss/config.zig` (204 lines).

use serde_json::{Map, Value};

pub const MAX_LAYERS: usize = 128;
pub const MAX_TOPK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Sliding,
    Full,
}

/// Why a field was refused (`gpt_oss refuses field <key>`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    pub fn set(&mut self, key: &str) {
        self.text = format!("gpt_oss refuses field {key}");
    }
    pub fn text(&self) -> &str {
        &self.text
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGptOssConfig,
    BadLayer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadGptOssConfig => "BadGptOssConfig",
            Error::BadLayer => "BadLayer",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original: u32,
    pub truncate: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub intermediate: u32,
    pub experts: u32,
    pub topk: u32,
    pub context: u32,
    pub initial_context: u32,
    pub window: u32,
    pub eps: f64,
    pub rope_theta: f64,
    pub swiglu_limit: f64,
    pub eos: u32,
    pub pad: u32,
    pub yarn: Yarn,
    pub layer: [Kind; MAX_LAYERS],
}

impl Config {
    /// Upstream: `config.zig:46  pub fn kind`.
    ///
    /// # Errors
    /// [`Error::BadLayer`] for a layer at or past the count.
    pub fn kind(&self, i: usize) -> Result<Kind, Error> {
        if i >= self.layers as usize {
            return Err(Error::BadLayer);
        }
        Ok(self.layer[i])
    }

    #[must_use]
    pub fn q_width(&self) -> u32 {
        self.heads * self.head_dim
    }

    #[must_use]
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }
}

pub fn bad(why: &mut Why, key: &str) -> Error {
    why.set(key);
    Error::BadGptOssConfig
}

fn field<'a>(
    o: &'a Map<String, Value>,
    key: &str,
    why: &mut Why,
) -> Result<&'a Value, Error> {
    o.get(key).ok_or_else(|| bad(why, key))
}

pub(crate) fn uint(o: &Map<String, Value>, key: &str, why: &mut Why) -> Result<u32, Error> {
    let v = field(o, key, why)?;
    let n = v.as_i64().ok_or_else(|| bad(why, key))?;
    if !(0..=i64::from(u32::MAX)).contains(&n) {
        return Err(bad(why, key));
    }
    Ok(n as u32)
}

fn positive(
    o: &Map<String, Value>,
    key: &str,
    limit: u32,
    why: &mut Why,
) -> Result<u32, Error> {
    let n = uint(o, key, why)?;
    if n == 0 || n > limit {
        return Err(bad(why, key));
    }
    Ok(n)
}

fn number(o: &Map<String, Value>, key: &str, why: &mut Why) -> Result<f64, Error> {
    let v = field(o, key, why)?;
    let n = match v {
        Value::Number(n) => n.as_f64().ok_or_else(|| bad(why, key))?,
        _ => return Err(bad(why, key)),
    };
    if !n.is_finite() {
        return Err(bad(why, key));
    }
    Ok(n)
}

fn word(
    o: &Map<String, Value>,
    key: &str,
    expected: &str,
    why: &mut Why,
) -> Result<(), Error> {
    let v = field(o, key, why)?;
    if v.as_str() != Some(expected) {
        return Err(bad(why, key));
    }
    Ok(())
}

fn flag(
    o: &Map<String, Value>,
    key: &str,
    expected: bool,
    why: &mut Why,
) -> Result<(), Error> {
    let v = field(o, key, why)?;
    if v.as_bool() != Some(expected) {
        return Err(bad(why, key));
    }
    Ok(())
}

fn quant(o: &Map<String, Value>, why: &mut Why) -> Result<(), Error> {
    let v = field(o, "quantization_config", why)?;
    let q = v
        .as_object()
        .ok_or_else(|| bad(why, "quantization_config"))?;
    if word(q, "quant_method", "mxfp4", why).is_err() {
        return Err(bad(why, "quantization_config.quant_method"));
    }
    if q.len() != 2 {
        return Err(bad(why, "quantization_config"));
    }
    let list = q
        .get("modules_to_not_convert")
        .ok_or_else(|| bad(why, "quantization_config.modules_to_not_convert"))?
        .as_array()
        .ok_or_else(|| bad(why, "quantization_config.modules_to_not_convert"))?;
    let expected = [
        "model.layers.*.self_attn",
        "model.layers.*.mlp.router",
        "model.embed_tokens",
        "lm_head",
    ];
    if list.len() != expected.len() {
        return Err(bad(why, "quantization_config.modules_to_not_convert"));
    }
    let mut seen = [false; 4];
    for entry in list {
        let Some(entry) = entry.as_str() else {
            return Err(bad(why, "quantization_config.modules_to_not_convert"));
        };
        let mut found = false;
        for (name, slot) in expected.iter().zip(&mut seen) {
            if *name == entry && !*slot {
                *slot = true;
                found = true;
                break;
            }
        }
        if !found {
            return Err(bad(why, "quantization_config.modules_to_not_convert"));
        }
    }
    Ok(())
}

fn rope(o: &Map<String, Value>, initial: u32, why: &mut Why) -> Result<Yarn, Error> {
    let v = field(o, "rope_scaling", why)?;
    let p = v.as_object().ok_or_else(|| bad(why, "rope_scaling"))?;
    if word(p, "rope_type", "yarn", why).is_err() {
        return Err(bad(why, "rope_scaling.rope_type"));
    }
    if flag(p, "truncate", false, why).is_err() {
        return Err(bad(why, "rope_scaling.truncate"));
    }
    let y = Yarn {
        factor: number(p, "factor", why).map_err(|_| bad(why, "rope_scaling.factor"))?,
        beta_fast: number(p, "beta_fast", why).map_err(|_| bad(why, "rope_scaling.beta_fast"))?,
        beta_slow: number(p, "beta_slow", why).map_err(|_| bad(why, "rope_scaling.beta_slow"))?,
        original: uint(p, "original_max_position_embeddings", why)
            .map_err(|_| bad(why, "rope_scaling.original_max_position_embeddings"))?,
        truncate: false,
    };
    if p.len() != 6 {
        return Err(bad(why, "rope_scaling"));
    }
    if y.factor < 1.0 {
        return Err(bad(why, "rope_scaling.factor"));
    }
    if y.beta_fast <= 0.0 {
        return Err(bad(why, "rope_scaling.beta_fast"));
    }
    if y.beta_slow <= 0.0 || y.beta_slow >= y.beta_fast {
        return Err(bad(why, "rope_scaling.beta_slow"));
    }
    if y.original != initial {
        return Err(bad(why, "rope_scaling.original_max_position_embeddings"));
    }
    Ok(y)
}

const KNOWN: [&str; 35] = [
    "architectures",
    "attention_bias",
    "attention_dropout",
    "eos_token_id",
    "experts_per_token",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initial_context_length",
    "initializer_range",
    "intermediate_size",
    "layer_types",
    "max_position_embeddings",
    "model_type",
    "num_attention_heads",
    "num_experts_per_tok",
    "num_hidden_layers",
    "num_key_value_heads",
    "num_local_experts",
    "output_router_logits",
    "pad_token_id",
    "quantization_config",
    "rms_norm_eps",
    "rope_scaling",
    "rope_theta",
    "router_aux_loss_coef",
    "sliding_window",
    "swiglu_limit",
    "tie_word_embeddings",
    "transformers_version",
    "use_cache",
    "vocab_size",
    "_name_or_path",
    "_commit_hash",
    "layer_types",
];

/// Upstream: `config.zig:146  pub fn parse`.
///
/// # Errors
/// [`Error::BadGptOssConfig`] naming the refused field in `why`.
pub fn parse(bytes: &[u8], why: &mut Why) -> Result<Config, Error> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| bad(why, "config.json"))?;
    let o = doc
        .as_object()
        .ok_or_else(|| bad(why, "config.json"))?;
    word(o, "model_type", "gpt_oss", why)?;
    let arch = field(o, "architectures", why)?;
    let arch = arch
        .as_array()
        .ok_or_else(|| bad(why, "architectures"))?;
    if arch.len() != 1 || arch[0].as_str() != Some("GptOssForCausalLM") {
        return Err(bad(why, "architectures"));
    }
    flag(o, "attention_bias", true, why)?;
    flag(o, "tie_word_embeddings", false, why)?;
    flag(o, "use_cache", true, why)?;
    flag(o, "output_router_logits", false, why)?;
    word(o, "hidden_act", "silu", why)?;
    if number(o, "attention_dropout", why)? != 0.0 {
        return Err(bad(why, "attention_dropout"));
    }
    quant(o, why)?;
    let initial = positive(o, "initial_context_length", 1 << 30, why)?;
    let mut c = Config {
        hidden: positive(o, "hidden_size", 65536, why)?,
        layers: positive(o, "num_hidden_layers", MAX_LAYERS as u32, why)?,
        vocab: positive(o, "vocab_size", 1 << 24, why)?,
        heads: positive(o, "num_attention_heads", 512, why)?,
        kv_heads: positive(o, "num_key_value_heads", 512, why)?,
        head_dim: positive(o, "head_dim", 256, why)?,
        intermediate: positive(o, "intermediate_size", 65536, why)?,
        experts: positive(o, "num_local_experts", 512, why)?,
        topk: positive(o, "experts_per_token", MAX_TOPK as u32, why)?,
        context: positive(o, "max_position_embeddings", 1 << 30, why)?,
        initial_context: initial,
        window: positive(o, "sliding_window", 1 << 30, why)?,
        eps: number(o, "rms_norm_eps", why)?,
        rope_theta: number(o, "rope_theta", why)?,
        swiglu_limit: number(o, "swiglu_limit", why)?,
        eos: uint(o, "eos_token_id", why)?,
        pad: uint(o, "pad_token_id", why)?,
        yarn: rope(o, initial, why)?,
        layer: [Kind::Full; MAX_LAYERS],
    };
    if c.hidden % 32 != 0 {
        return Err(bad(why, "hidden_size"));
    }
    if c.intermediate % 32 != 0 {
        return Err(bad(why, "intermediate_size"));
    }
    if c.heads % c.kv_heads != 0 {
        return Err(bad(why, "num_attention_heads"));
    }
    if c.head_dim % 2 != 0 {
        return Err(bad(why, "head_dim"));
    }
    if c.topk > c.experts {
        return Err(bad(why, "experts_per_token"));
    }
    if o.contains_key("num_experts_per_tok")
        && uint(o, "num_experts_per_tok", why)? != c.topk
    {
        return Err(bad(why, "num_experts_per_tok"));
    }
    if c.eps <= 0.0 {
        return Err(bad(why, "rms_norm_eps"));
    }
    if c.rope_theta <= 0.0 {
        return Err(bad(why, "rope_theta"));
    }
    if c.swiglu_limit <= 0.0 {
        return Err(bad(why, "swiglu_limit"));
    }
    if c.initial_context > c.context {
        return Err(bad(why, "initial_context_length"));
    }
    if c.window > c.context {
        return Err(bad(why, "sliding_window"));
    }
    if c.eos >= c.vocab {
        return Err(bad(why, "eos_token_id"));
    }
    if c.pad >= c.vocab {
        return Err(bad(why, "pad_token_id"));
    }
    let kinds = field(o, "layer_types", why)?;
    let kinds = kinds
        .as_array()
        .ok_or_else(|| bad(why, "layer_types"))?;
    if kinds.len() != c.layers as usize {
        return Err(bad(why, "layer_types"));
    }
    for (i, v) in kinds.iter().enumerate() {
        c.layer[i] = match v.as_str() {
            Some("sliding_attention") => Kind::Sliding,
            Some("full_attention") => Kind::Full,
            _ => return Err(bad(why, "layer_types")),
        };
    }
    for key in o.keys() {
        if !KNOWN.contains(&key.as_str()) {
            return Err(bad(why, key));
        }
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation;

    const REAL: &str = include_str!("../fixtures/config.json");

    fn load() -> Config {
        let mut why = Why::default();
        parse(REAL.as_bytes(), &mut why).unwrap()
    }

    /// Mirrors config_test.zig:13.
    #[test]
    fn gpt_oss_real_config_preserves_explicit_heads_layers_routing_and_yarn_fields() {
        let c = load();
        assert_eq!(2880, c.hidden);
        assert_eq!(4096, c.q_width());
        assert_eq!(512, c.kv_width());
        assert_eq!(32, c.experts);
        assert_eq!(4, c.topk);
        assert_eq!(131072, c.context);
        assert_eq!(128, c.window);
        assert_eq!(7.0, c.swiglu_limit);
        assert_eq!(150000.0, c.rope_theta);
        assert_eq!(32.0, c.yarn.factor);
        assert_eq!(32.0, c.yarn.beta_fast);
        assert_eq!(1.0, c.yarn.beta_slow);
        assert!(!c.yarn.truncate);
        for layer in 0..24usize {
            assert_eq!(
                if layer % 2 == 0 {
                    Kind::Sliding
                } else {
                    Kind::Full
                },
                c.kind(layer).unwrap()
            );
        }
        assert_eq!(c.kind(24), Err(Error::BadLayer));
    }

    fn refused(before: &str, after: &str, field: &str) {
        assert!(REAL.contains(before), "missing {before:?}");
        let changed = REAL.replace(before, after);
        assert_ne!(REAL, changed);
        let mut why = Why::default();
        assert_eq!(
            parse(changed.as_bytes(), &mut why).unwrap_err(),
            Error::BadGptOssConfig
        );
        assert!(
            why.text().contains(field),
            "why {:?} does not name {field:?}",
            why.text()
        );
    }

    /// Mirrors config_test.zig:41.
    #[test]
    fn gpt_oss_refusals_name_the_field_before_geometry_or_unsupported_math_can_be_used() {
        let cases: [(&str, &str, &str); 32] = [
            ("\"gpt_oss\"", "\"other\"", "model_type"),
            ("GptOssForCausalLM", "OtherForCausalLM", "architectures"),
            ("\"hidden_size\": 2880", "\"hidden_size\": 0", "hidden_size"),
            ("\"hidden_size\": 2880", "\"hidden_size\": 2881", "hidden_size"),
            (
                "\"num_hidden_layers\": 24",
                "\"num_hidden_layers\": 129",
                "num_hidden_layers",
            ),
            (
                "\"num_attention_heads\": 64",
                "\"num_attention_heads\": 63",
                "num_attention_heads",
            ),
            (
                "\"num_key_value_heads\": 8",
                "\"num_key_value_heads\": 0",
                "num_key_value_heads",
            ),
            ("\"head_dim\": 64", "\"head_dim\": 0", "head_dim"),
            (
                "\"experts_per_token\": 4",
                "\"experts_per_token\": 33",
                "experts_per_token",
            ),
            (
                "\"num_experts_per_tok\": 4",
                "\"num_experts_per_tok\": 3",
                "num_experts_per_tok",
            ),
            (
                "\"num_local_experts\": 32",
                "\"num_local_experts\": -1",
                "num_local_experts",
            ),
            (
                "\"intermediate_size\": 2880",
                "\"intermediate_size\": 31",
                "intermediate_size",
            ),
            (
                "sliding_attention",
                "unknown_attention",
                "layer_types",
            ),
            (
                "\"layer_types\":",
                "\"other_layer_types\":",
                "layer_types",
            ),
            (
                "\"sliding_window\": 128",
                "\"sliding_window\": 0",
                "sliding_window",
            ),
            (
                "\"attention_bias\": true",
                "\"attention_bias\": false",
                "attention_bias",
            ),
            (
                "\"attention_dropout\": 0.0",
                "\"attention_dropout\": 0.1",
                "attention_dropout",
            ),
            (
                "\"hidden_act\": \"silu\"",
                "\"hidden_act\": \"gelu\"",
                "hidden_act",
            ),
            (
                "\"tie_word_embeddings\": false",
                "\"tie_word_embeddings\": true",
                "tie_word_embeddings",
            ),
            ("\"rms_norm_eps\": 1e-05", "\"rms_norm_eps\": -1", "rms_norm_eps"),
            ("\"rope_theta\": 150000", "\"rope_theta\": 0", "rope_theta"),
            (
                "\"rope_type\": \"yarn\"",
                "\"rope_type\": \"linear\"",
                "rope_scaling.rope_type",
            ),
            ("\"factor\": 32.0", "\"factor\": 0", "rope_scaling.factor"),
            (
                "\"beta_slow\": 1.0",
                "\"beta_slow\": 33",
                "rope_scaling.beta_slow",
            ),
            (
                "\"truncate\": false",
                "\"truncate\": true",
                "rope_scaling.truncate",
            ),
            (
                "\"original_max_position_embeddings\": 4096",
                "\"original_max_position_embeddings\": 2048",
                "rope_scaling.original_max_position_embeddings",
            ),
            (
                "\"quant_method\": \"mxfp4\"",
                "\"quant_method\": \"nvfp4\"",
                "quantization_config.quant_method",
            ),
            (
                "model.layers.*.mlp.router",
                "model.layers.*.mlp.other",
                "quantization_config.modules_to_not_convert",
            ),
            (
                "\"eos_token_id\": 200002",
                "\"eos_token_id\": 201088",
                "eos_token_id",
            ),
            ("\"use_cache\": true", "\"use_cache\": false", "use_cache"),
            (
                "\"output_router_logits\": false",
                "\"output_router_logits\": true",
                "output_router_logits",
            ),
            (
                "\"swiglu_limit\": 7.0",
                "\"swiglu_limit\": 0",
                "swiglu_limit",
            ),
        ];
        for (before, after, field) in cases {
            refused(before, after, field);
        }
        refused(
            "\"vocab_size\": 201088",
            "\"vocab_size\": 201088, \"unknown_attention\": true",
            "unknown_attention",
        );
    }

    /// Mirrors config_test.zig:80.
    #[test]
    fn gpt_oss_layer_schedule_is_read_rather_than_regenerated_from_parity() {
        let changed = REAL.replace("sliding_attention", "full_attention");
        let mut why = Why::default();
        let c = parse(changed.as_bytes(), &mut why).unwrap();
        for layer in 0..c.layers as usize {
            assert_eq!(Kind::Full, c.kind(layer).unwrap());
        }
    }

    /// Mirrors config_test.zig:88.
    #[test]
    fn gpt_oss_generation_stop_ids_retain_all_three_supplied_endings() {
        let c = load();
        let mut why = Why::default();
        let g = generation::parse(
            include_str!("../fixtures/generation_config.json").as_bytes(),
            c.vocab,
            &mut why,
        )
        .unwrap();
        assert!(g.sample);
        assert_eq!(199998, g.bos);
        assert_eq!(&[200002, 199999, 200012], &g.eos[..g.eos_n]);
        assert!(g.stops(200012) && !g.stops(200007));
        assert_eq!(
            generation::parse(br#"{"bos_token_id":-1}"#, c.vocab, &mut why).unwrap_err(),
            Error::BadGptOssConfig
        );
        assert!(why.text().contains("bos_token_id"));
    }
}
