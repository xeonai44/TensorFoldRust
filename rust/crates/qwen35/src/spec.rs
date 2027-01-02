//! The Python `Spec` of a Qwen3.5 text tower, its admission helpers and the
//! geometry the kernels index.
//!
//! Port of `zig/src/families/qwen3_5/config.zig`'s `Spec` half (`Spec`,
//! `declared`, `textTower`, `pickObject`, `isTied`, `geometry` and their JSON
//! helpers). The port's `Config` remains the 2B admission.

use serde_json::{Map, Value};
use tensorfold_core::qwen35_layers as layers;
use tensorfold_core::qwen35_rules as rules;
use tensorfold_core::rope_config;

/// The family's config checks (upstream's `checks` re-export).
pub use crate::config_checks as checks;

/// The most decoder layers a config may declare.
pub use crate::config_checks::MAX_LAYERS;

/// The spec reader's refusals (config.zig's own set plus the checks').
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    MissingField,
    UnsupportedModel,
    InvalidMoe,
    InvalidRotary,
    Json,
    UnsupportedActivation,
    UnsupportedAttentionGate,
    UnsupportedStateType,
    BadTiedHead,
    BadLayerTypes,
    UnsupportedLayerTypes,
    BadFullAttentionInterval,
    LayerTypesContradictFullAttentionInterval,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidConfig => "InvalidConfig",
            Error::MissingField => "MissingField",
            Error::UnsupportedModel => "UnsupportedModel",
            Error::InvalidMoe => "InvalidMoe",
            Error::InvalidRotary => "InvalidRotary",
            Error::Json => "Json",
            Error::UnsupportedActivation => "UnsupportedActivation",
            Error::UnsupportedAttentionGate => "UnsupportedAttentionGate",
            Error::UnsupportedStateType => "UnsupportedStateType",
            Error::BadTiedHead => "BadTiedHead",
            Error::BadLayerTypes => "BadLayerTypes",
            Error::UnsupportedLayerTypes => "UnsupportedLayerTypes",
            Error::BadFullAttentionInterval => "BadFullAttentionInterval",
            Error::LayerTypesContradictFullAttentionInterval => {
                "LayerTypesContradictFullAttentionInterval"
            }
        })
    }
}

impl std::error::Error for Error {}

impl From<rules::Error> for Error {
    fn from(e: rules::Error) -> Self {
        match e {
            rules::Error::UnsupportedActivation => Error::UnsupportedActivation,
            rules::Error::UnsupportedAttentionGate => Error::UnsupportedAttentionGate,
            rules::Error::UnsupportedStateType => Error::UnsupportedStateType,
            rules::Error::BadTiedHead => Error::BadTiedHead,
        }
    }
}

impl From<layers::Error> for Error {
    fn from(e: layers::Error) -> Self {
        match e {
            layers::Error::BadLayerTypes => Error::BadLayerTypes,
            layers::Error::UnsupportedLayerTypes => Error::UnsupportedLayerTypes,
            layers::Error::BadFullAttentionInterval => Error::BadFullAttentionInterval,
            layers::Error::LayerTypesContradictFullAttentionInterval => {
                Error::LayerTypesContradictFullAttentionInterval
            }
        }
    }
}

impl From<checks::Error> for Error {
    fn from(e: checks::Error) -> Self {
        match e {
            checks::Error::InvalidConfig
            | checks::Error::ZeroHeadCount
            | checks::Error::BadEos
            | checks::Error::TooManyEos
            | checks::Error::MissingEos => Error::InvalidConfig,
            checks::Error::InvalidRotary => Error::InvalidRotary,
            checks::Error::Rules(e) => Error::from(e),
            checks::Error::Layers(e) => Error::from(e),
        }
    }
}

/// The Python `Spec`, plus the shared expert's width and the MTP layer count
/// the config declares (config.zig:264 Spec).
#[derive(Clone, Debug)]
pub struct Spec {
    pub hidden: usize,
    pub intermediate: usize,
    pub n_layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub vocab: usize,
    pub eps: f64,
    pub rope_theta: f64,
    pub rotary_dim: usize,
    pub bits: u8,
    pub group: u16,
    pub experts: usize,
    pub top_k: usize,
    pub moe_width: usize,
    pub shared_width: usize,
    pub mtp_layers: usize,
    /// Each layer's kind, true for full attention (the others are gated
    /// delta-net).
    pub full_layers: [bool; MAX_LAYERS],
    pub mrope: checks::Mrope,
    pub max_position: usize,
}

impl Spec {
    /// Whether layer `index` is full attention (the others are gated
    /// delta-net).
    pub fn full(&self, index: usize) -> bool {
        self.full_layers[index]
    }

    pub fn key_width(&self) -> usize {
        self.key_heads * self.key_dim
    }

    pub fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }
}

fn object_of(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::InvalidConfig)
}

fn truthy_value(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(x) => !x.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `int(x)` of a JSON number.
fn to_int(v: &Value) -> Result<usize, Error> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_u64() {
                usize::try_from(i).map_err(|_| Error::InvalidConfig)
            } else if let Some(f) = n.as_f64()
                && (0.0..1e15).contains(&f)
            {
                Ok(f as usize)
            } else {
                Err(Error::InvalidConfig)
            }
        }
        _ => Err(Error::InvalidConfig),
    }
}

fn number_of(v: &Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::InvalidConfig)
}

fn required_int(o: &Map<String, Value>, name: &str) -> Result<usize, Error> {
    to_int(o.get(name).ok_or(Error::MissingField)?)
}

/// `int(o.get(name, default) or 0)`: absent is `default`, null or zero is 0.
fn optional_int(o: &Map<String, Value>, name: &str, default: usize) -> Result<usize, Error> {
    match o.get(name) {
        None => Ok(default),
        Some(v) if !truthy_value(v) => Ok(0),
        Some(v) => to_int(v),
    }
}

/// The config's root object, when its model_type is a Qwen3.5 text model,
/// dense or sparse, and its tied head readable (config.zig:307 declared).
///
/// # Errors
/// A JSON refusal, another model, or a bad tied-head declaration.
pub fn declared(bytes: &[u8]) -> Result<Map<String, Value>, Error> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| Error::Json)?;
    let doc = object_of(&doc)?.clone();
    let kind = doc.get("model_type").ok_or(Error::UnsupportedModel)?;
    let Some(kind) = kind.as_str() else {
        return Err(Error::UnsupportedModel);
    };
    if !(kind == "qwen3_5" || kind == "qwen3_5_moe") {
        return Err(Error::UnsupportedModel);
    }
    let tower = text_tower(&doc)?;
    let _ = rules::tied(&doc, &tower, rules::Backend::Hip)?;
    Ok(doc)
}

/// The text tower's object: `text_config` when the config has one, else the
/// root itself (config.zig:316 textTower).
///
/// # Errors
/// [`Error::InvalidConfig`] when `text_config` is not an object.
pub fn text_tower(doc: &Map<String, Value>) -> Result<Map<String, Value>, Error> {
    match doc.get("text_config") {
        Some(v) if truthy_value(v) => Ok(object_of(v)?.clone()),
        _ => Ok(doc.clone()),
    }
}

/// `cfg.get(key) or text.get(key) or {}`, an object
/// (config.zig:321 pickObject).
///
/// # Errors
/// [`Error::InvalidConfig`] when the found value is not an object.
pub fn pick_object(
    doc: &Map<String, Value>,
    tower: &Map<String, Value>,
    key: &str,
) -> Result<Map<String, Value>, Error> {
    for source in [doc, tower] {
        if let Some(v) = source.get(key)
            && truthy_value(v)
        {
            return Ok(object_of(v)?.clone());
        }
    }
    Ok(Map::new())
}

/// `tie_word_embeddings` by the shared row: text_config's, else the root's,
/// else untied; a bad key is refused (config.zig:327 isTied).
///
/// # Errors
/// [`Error::UnsupportedModel`] for a non-flag or a disagreement.
pub fn is_tied(doc: &Map<String, Value>, tower: &Map<String, Value>) -> Result<bool, Error> {
    Ok(rules::tied(doc, tower, rules::Backend::Hip)?)
}

/// The Spec of a text tower whose weights are `bits` wide in groups of
/// `group_size` (config.zig:332 geometry).
///
/// # Errors
/// A malformed field, an unsupported MoE or rotary geometry, or a check's
/// refusal.
pub fn geometry(tower: &Map<String, Value>, bits: u8, group_size: u16) -> Result<Spec, Error> {
    let experts = optional_int(tower, "num_experts", 0)?;
    let top_k = optional_int(tower, "num_experts_per_tok", 0)?;
    let moe_width = optional_int(tower, "moe_intermediate_size", 0)?;
    if experts != 0 {
        if top_k == 0 || top_k > experts || moe_width == 0 {
            return Err(Error::InvalidMoe);
        }
        if let Some(v) = tower.get("norm_topk_prob")
            && !truthy_value(v)
        {
            return Err(Error::InvalidMoe);
        }
    }
    let model_width = required_int(tower, "hidden_size")?;
    let attn_heads = required_int(tower, "num_attention_heads")?;
    // before hidden / heads below; the other counts in checks.products
    checks::heads(&[attn_heads])?;
    let per_head = match tower.get("head_dim") {
        Some(v) if truthy_value(v) => to_int(v)?,
        _ => model_width / attn_heads,
    };
    let rope = match tower.get("rope_parameters") {
        Some(v) if truthy_value(v) => object_of(v)?.clone(),
        _ => Map::new(),
    };
    let default_partial = Value::from(0.25);
    let partial = number_of(
        rope_config::pick(
            Some(&rope),
            tower,
            "partial_rotary_factor",
            rope_config::From::Both,
        )
        .unwrap_or(&default_partial),
    )?;
    let product = per_head as f64 * partial;
    if !(product >= 0.0 && product <= per_head as f64) {
        return Err(Error::InvalidRotary);
    }
    let rotary: usize = product as usize;
    let default_theta = Value::from(10_000_000);
    let base = number_of(
        rope_config::pick(Some(&rope), tower, "rope_theta", rope_config::From::Truthy)
            .unwrap_or(&default_theta),
    )?;
    let default_eps = Value::from(1e-6);
    let mut spec = Spec {
        hidden: model_width,
        intermediate: optional_int(tower, "intermediate_size", 0)?,
        n_layers: required_int(tower, "num_hidden_layers")?,
        heads: attn_heads,
        kv_heads: required_int(tower, "num_key_value_heads")?,
        head_dim: per_head,
        key_heads: required_int(tower, "linear_num_key_heads")?,
        value_heads: required_int(tower, "linear_num_value_heads")?,
        key_dim: required_int(tower, "linear_key_head_dim")?,
        value_dim: required_int(tower, "linear_value_head_dim")?,
        conv: required_int(tower, "linear_conv_kernel_dim")?,
        vocab: required_int(tower, "vocab_size")?,
        eps: number_of(tower.get("rms_norm_eps").unwrap_or(&default_eps))?,
        rope_theta: base,
        rotary_dim: rotary,
        bits,
        group: group_size,
        experts,
        top_k,
        moe_width,
        shared_width: optional_int(tower, "shared_expert_intermediate_size", 0)?,
        mtp_layers: optional_int(tower, "mtp_num_hidden_layers", 0)?,
        full_layers: [false; MAX_LAYERS],
        mrope: checks::Mrope::default(),
        max_position: 262144,
    };
    if rotary % 2 != 0 || rotary == 0 || rotary > per_head {
        return Err(Error::InvalidRotary);
    }
    checks::computes(tower)?;
    checks::products(&checks::Sizes {
        hidden: spec.hidden,
        intermediate: spec.intermediate,
        vocab: spec.vocab,
        heads: spec.heads,
        kv_heads: spec.kv_heads,
        head_dim: spec.head_dim,
        key_heads: spec.key_heads,
        value_heads: spec.value_heads,
        key_dim: spec.key_dim,
        value_dim: spec.value_dim,
        conv: spec.conv,
        experts: spec.experts,
        moe_width: spec.moe_width,
        shared_width: spec.shared_width,
    })?;
    checks::layers(&mut spec.full_layers, tower, spec.n_layers)?;
    spec.mrope = checks::mrope(&rope, rotary)?;
    checks::default_rope(tower, &rope)?;
    spec.max_position = checks::max_position(tower)?;
    if spec.max_position > 262144 {
        // past the trained window only with scaled rope
        return Err(Error::InvalidConfig);
    }
    Ok(spec)
}

#[cfg(test)]
impl Spec {
    /// A small served spec for the cuts' walks.
    pub fn sample() -> Spec {
        Spec {
            hidden: 2048,
            intermediate: 6144,
            n_layers: 24,
            heads: 16,
            kv_heads: 4,
            head_dim: 256,
            key_heads: 16,
            value_heads: 32,
            key_dim: 128,
            value_dim: 128,
            conv: 4,
            vocab: 1000,
            eps: 1e-6,
            rope_theta: 1e7,
            rotary_dim: 64,
            bits: 4,
            group: 64,
            experts: 0,
            top_k: 0,
            moe_width: 0,
            shared_width: 0,
            mtp_layers: 0,
            full_layers: [false; MAX_LAYERS],
            mrope: checks::Mrope::default(),
            max_position: 262144,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's sample (config.zig:439): the text tower parses into the
    /// Python Spec.
    const SAMPLE: &str = r#"{"model_type": "qwen3_5", "tie_word_embeddings": false,
 "text_config": {"hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 8,
   "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
   "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
   "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "vocab_size": 248320,
   "rms_norm_eps": 1e-06, "full_attention_interval": 4, "mtp_num_hidden_layers": 1,
   "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention",
     "linear_attention", "linear_attention", "linear_attention", "full_attention"],
   "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#;

    #[test]
    fn the_text_tower_parses_into_the_python_spec() {
        let doc = declared(SAMPLE.as_bytes()).unwrap();
        let tower = text_tower(&doc).unwrap();
        let s = geometry(&tower, 4, 64).unwrap();
        assert_eq!(s.hidden, 4096);
        assert_eq!(s.intermediate, 12288);
        assert_eq!(s.rotary_dim, 64);
        assert_eq!(s.head_dim, 256);
        assert_eq!(s.key_width(), 2048);
        assert_eq!(s.value_width(), 4096);
        assert_eq!(s.rope_theta, 10_000_000.0);
        assert_eq!(s.eps, 1e-6);
        assert_eq!(s.bits, 4);
        assert_eq!(s.group, 64);
        assert_eq!(s.experts, 0);
        assert_eq!(s.mtp_layers, 1);
        assert!(!is_tied(&doc, &tower).unwrap());
        assert!(s.full(3) && s.full(7) && !s.full(0) && !s.full(4));
    }

    /// Another model, a missing field and a malformed rotary refuse.
    #[test]
    fn a_foreign_model_and_a_bad_geometry_refuse() {
        assert_eq!(
            declared(br#"{"model_type": "qwen3"}"#).err(),
            Some(Error::UnsupportedModel)
        );
        assert_eq!(declared(b"not json").err(), Some(Error::Json));
        let doc = declared(SAMPLE.as_bytes()).unwrap();
        let tower = text_tower(&doc).unwrap();
        assert_eq!(geometry(&tower, 4, 64).map(|s| s.max_position), Ok(262144));
        let mut missing = tower.clone();
        missing.remove("hidden_size");
        assert_eq!(geometry(&missing, 4, 64).err(), Some(Error::MissingField));
        // a zero rotary width refuses
        let mut odd = tower.clone();
        odd.insert(
            "rope_parameters".into(),
            serde_json::json!({"rope_theta": 10000000, "partial_rotary_factor": 0.0}),
        );
        assert_eq!(geometry(&odd, 4, 64).err(), Some(Error::InvalidRotary));
    }

    const TOP_LEVEL: &str = r#"{"model_type": "qwen3_5_moe",
 "hidden_size": 2048, "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
 "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
 "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "vocab_size": 1000, "rope_theta": 5000000,
 "partial_rotary_factor": 0.5, "num_experts": 256, "num_experts_per_tok": 8,
 "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512}"#;

    /// Mirrors `config.zig:472` test "a top-level config, the partial rotary default and the MoE fields".
    #[test]
    fn a_top_level_config_the_partial_rotary_default_and_moe_fields() {
        let doc = declared(TOP_LEVEL.as_bytes()).unwrap();
        let tower = text_tower(&doc).unwrap();
        let s = geometry(&tower, 8, 64).unwrap();
        assert!(!is_tied(&doc, &tower).unwrap());
        assert_eq!(128, s.head_dim);
        assert_eq!(64, s.rotary_dim);
        assert_eq!(5_000_000.0, s.rope_theta);
        assert_eq!(256, s.experts);
        assert_eq!(8, s.top_k);
        assert_eq!(512, s.moe_width);
        assert_eq!(512, s.shared_width);
        assert_eq!(0, s.intermediate);
        assert!(s.full(3) && !s.full(0) && !s.full(2));
    }

    /// Mirrors `config.zig:498` test "HIP's tied head: text_config's key, else the root's, untied when absent; a disagreement or a non-flag refused".
    #[test]
    fn hips_tied_head_text_config_root_or_absent_and_refusals() {
        let cases: [(&str, &str, Option<bool>); 10] = [
            ("", "", Some(false)),
            ("", "\"tie_word_embeddings\": true, ", Some(true)),
            ("", "\"tie_word_embeddings\": false, ", Some(false)),
            ("\"tie_word_embeddings\": true, ", "", Some(true)),
            (
                "\"tie_word_embeddings\": true, ",
                "\"tie_word_embeddings\": true, ",
                Some(true),
            ),
            (
                "\"tie_word_embeddings\": false, ",
                "\"tie_word_embeddings\": true, ",
                None,
            ),
            (
                "\"tie_word_embeddings\": true, ",
                "\"tie_word_embeddings\": false, ",
                None,
            ),
            ("", "\"tie_word_embeddings\": 1, ", Some(true)),
            ("", "\"tie_word_embeddings\": \"yes\", ", None),
            ("\"tie_word_embeddings\": null, ", "", None),
        ];
        let body_start = SAMPLE.find("\"hidden_size\"").unwrap();
        let body = &SAMPLE[body_start..];
        for (root, inner, want) in cases {
            let text =
                format!("{{\"model_type\": \"qwen3_5\", {root}\"text_config\": {{{inner}{body}");
            let got = declared(text.as_bytes()).and_then(|doc| {
                let tower = text_tower(&doc)?;
                is_tied(&doc, &tower)
            });
            match want {
                Some(want) => assert_eq!(got, Ok(want), "{text}"),
                None => assert_eq!(got, Err(Error::BadTiedHead), "{text}"),
            }
        }
    }

    /// Mirrors `config.zig:526` test "the geometry refuses what the kernels do not compute and sizes past 32 bits".
    #[test]
    fn the_geometry_refuses_what_the_kernels_do_not_compute_and_past_32_bits() {
        let cases: [(&str, &str, Error); 8] = [
            (
                "\"rms_norm_eps\"",
                "\"hidden_act\": \"gelu\", \"rms_norm_eps\"",
                Error::UnsupportedActivation,
            ),
            (
                "\"rms_norm_eps\"",
                "\"output_gate_type\": \"sigmoid\", \"rms_norm_eps\"",
                Error::UnsupportedAttentionGate,
            ),
            (
                "\"rms_norm_eps\"",
                "\"mamba_ssm_dtype\": \"bfloat16\", \"rms_norm_eps\"",
                Error::UnsupportedStateType,
            ),
            (
                "\"vocab_size\": 248320",
                "\"vocab_size\": 1048576",
                Error::InvalidConfig,
            ),
            (
                "\"rope_theta\": 10000000,",
                "\"rope_type\": \"yarn\", \"factor\": 4.0, \"rope_theta\": 10000000,",
                Error::InvalidRotary,
            ),
            (
                "\"rope_theta\": 10000000,",
                "\"type\": \"yarn\", \"rope_theta\": 10000000,",
                Error::InvalidRotary,
            ),
            (
                "\"rms_norm_eps\"",
                "\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4.0}, \"rms_norm_eps\"",
                Error::InvalidRotary,
            ),
            (
                "\"rms_norm_eps\"",
                "\"max_position_embeddings\": 1048576, \"rms_norm_eps\"",
                Error::InvalidConfig,
            ),
        ];
        for (from, to, want) in cases {
            let text = SAMPLE.replacen(from, to, 1);
            assert_ne!(text, SAMPLE, "{from}");
            let tower = text_tower(&declared(text.as_bytes()).unwrap()).unwrap();
            assert_eq!(geometry(&tower, 4, 64).err(), Some(want), "{to}");
        }
    }

    /// Mirrors `config.zig:548` test "the Python loader's refusals".
    #[test]
    fn the_python_loaders_refusals() {
        let wrong = SAMPLE.replacen("\"qwen3_5\"", "\"llama\"", 1);
        assert_ne!(wrong, SAMPLE);
        assert_eq!(
            declared(wrong.as_bytes()).err(),
            Some(Error::UnsupportedModel)
        );
        let mixed = SAMPLE.replacen("\"full_attention\"],", "\"linear_attention\"],", 1);
        assert_ne!(mixed, SAMPLE);
        let tower = text_tower(&declared(mixed.as_bytes()).unwrap()).unwrap();
        assert_eq!(
            geometry(&tower, 4, 64).err(),
            Some(Error::LayerTypesContradictFullAttentionInterval)
        );
        let unset = mixed.replacen(
            "\"full_attention_interval\": 4,",
            "\"full_attention_interval\": null,",
            1,
        );
        assert_ne!(unset, mixed);
        let tower = text_tower(&declared(unset.as_bytes()).unwrap()).unwrap();
        let s = geometry(&tower, 4, 64).unwrap();
        assert!(s.full(3) && !s.full(7));
        let types = SAMPLE.replacen("\"full_attention\"],", "\"sliding_attention\"],", 1);
        assert_ne!(types, SAMPLE);
        let tower = text_tower(&declared(types.as_bytes()).unwrap()).unwrap();
        assert_eq!(
            geometry(&tower, 4, 64).err(),
            Some(Error::UnsupportedLayerTypes)
        );
        let moe = SAMPLE.replacen(
            "\"vocab_size\"",
            "\"num_experts\": 8, \"num_experts_per_tok\": 9, \"vocab_size\"",
            1,
        );
        assert_ne!(moe, SAMPLE);
        let tower = text_tower(&declared(moe.as_bytes()).unwrap()).unwrap();
        assert_eq!(geometry(&tower, 4, 64).err(), Some(Error::InvalidMoe));
    }
}
