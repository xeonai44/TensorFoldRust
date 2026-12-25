//! Gemma 4's MTP assistant (gemma4_unified_assistant): config admitted, bf16
//! linears and the tied head made 4-bit.
//!
//! Port of `zig/src/families/gemma4/assistant_weights.zig` (301 lines): the
//! host config admission, tensor shape table and pure lane-layout checks.
//! The Metal buffers and the `dflash_weights` loader stay device-bound gaps.

use crate::config::{self as cfg, Geometry};
use serde_json::{Map, Value};

/// A linear's stored shape and format (the host subset of `gemma4/weights.zig`'s
/// `Linear`: the Metal buffers are not part of the layout check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub bits: u8,
    pub group: u16,
    pub y_stride: Option<usize>,
}

/// Layers an admitted assistant has at most: the size of per-layer arrays.
pub const MAX_LAYERS: usize = 8;
/// The stock assistant's sizes (google/gemma-4-12B-it-assistant); another
/// config is refused with its reason.
const STOCK: (u32, u32, u32, u32) = (1024, 4, 8192, 16); // hidden, layers, intermediate, heads

/// Why the assistant config or layout was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedAssistantType,
    AssistantOrderedEmbeddingsNotServed,
    AssistantForAnotherTarget,
    UnsupportedAssistantQuantization,
    UnsupportedAssistantGeometry,
    UnsupportedAssistantRotary,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::UnsupportedAssistantType => "UnsupportedAssistantType",
            Error::AssistantOrderedEmbeddingsNotServed => {
                "AssistantOrderedEmbeddingsNotServed"
            }
            Error::AssistantForAnotherTarget => "AssistantForAnotherTarget",
            Error::UnsupportedAssistantQuantization => "UnsupportedAssistantQuantization",
            Error::UnsupportedAssistantGeometry => "UnsupportedAssistantGeometry",
            Error::UnsupportedAssistantRotary => "UnsupportedAssistantRotary",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub layers: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub heads: u32,
    /// Each layer's kind: true for a sliding layer (the target's last sliding
    /// cache), false for a full one.
    pub sliding: [bool; MAX_LAYERS],
    /// The assistant's sizes as the glue's geometry: its width, its query heads
    /// over the target's key heads.
    pub glue: Geometry,
}

impl Config {
    /// `geo`: the target's sizes, whose width the assistant was trained on and
    /// whose caches it reads.
    ///
    /// Upstream: `assistant_weights.zig:31  pub fn read`.
    ///
    /// # Errors
    /// As [`Config::parse`].
    pub fn read(bytes: &[u8], geo: &Geometry) -> Result<Config, Error> {
        Config::parse(bytes, geo)
    }

    /// Upstream: `assistant_weights.zig:39  pub fn parse`.
    ///
    /// # Errors
    /// The assistant config refusals.
    pub fn parse(bytes: &[u8], geo: &Geometry) -> Result<Config, Error> {
        let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadDraftConfig)?;
        let o = parsed.as_object().ok_or(Error::BadDraftConfig)?;
        if !is_string(o.get("model_type"), "gemma4_unified_assistant") {
            return Err(Error::UnsupportedAssistantType);
        }
        if is_true(o, "use_ordered_embeddings") {
            return Err(Error::AssistantOrderedEmbeddingsNotServed);
        }
        if integer(o, "backbone_hidden_size")? != geo.hidden as i64 {
            return Err(Error::AssistantForAnotherTarget);
        }
        if o.get("quantization").is_some() || o.get("quantization_config").is_some() {
            return Err(Error::UnsupportedAssistantQuantization);
        }
        let t = o
            .get("text_config")
            .and_then(Value::as_object)
            .ok_or(Error::BadDraftConfig)?;
        if !is_string(t.get("model_type"), "gemma4_unified_text") {
            return Err(Error::BadDraftConfig);
        }
        let layers = u32::try_from(integer(t, "num_hidden_layers")?)
            .map_err(|_| Error::BadDraftConfig)?;
        let hidden =
            u32::try_from(integer(t, "hidden_size")?).map_err(|_| Error::BadDraftConfig)?;
        let intermediate =
            u32::try_from(integer(t, "intermediate_size")?).map_err(|_| Error::BadDraftConfig)?;
        let heads =
            u32::try_from(integer(t, "num_attention_heads")?).map_err(|_| Error::BadDraftConfig)?;
        let mut c = Config {
            layers,
            hidden,
            intermediate,
            heads,
            sliding: [true; MAX_LAYERS],
            glue: Geometry::DEFAULT,
        };
        if c.hidden != STOCK.0
            || c.layers != STOCK.1
            || c.intermediate != STOCK.2
            || c.heads != STOCK.3
        {
            return Err(Error::UnsupportedAssistantGeometry);
        }
        if integer(t, "num_key_value_heads")? != geo.sliding_kv_heads as i64
            || integer(t, "num_global_key_value_heads")? != geo.global_kv_heads as i64
        {
            return Err(Error::AssistantForAnotherTarget);
        }
        if integer(t, "num_kv_shared_layers")? != i64::from(c.layers) {
            return Err(Error::UnsupportedAssistantGeometry); // every layer reads the target's
        }
        let dims = [
            ("head_dim", cfg::SLIDING_DIM),
            ("global_head_dim", cfg::GLOBAL_DIM),
            ("sliding_window", cfg::WINDOW),
            ("vocab_size", cfg::VOCAB),
        ];
        for (key, want) in dims {
            if integer(t, key)? != want as i64 {
                return Err(Error::UnsupportedAssistantGeometry);
            }
        }
        if is_true(t, "enable_moe_block")
            || is_true(t, "use_double_wide_mlp")
            || is_true(t, "attention_bias")
        {
            return Err(Error::UnsupportedAssistantGeometry);
        }
        if let Some(v) = t.get("hidden_size_per_layer_input") {
            if v.as_i64() != Some(0) {
                return Err(Error::UnsupportedAssistantGeometry);
            }
        }
        if !is_true(t, "attention_k_eq_v") || !is_true(t, "tie_word_embeddings") {
            return Err(Error::UnsupportedAssistantGeometry);
        }
        if !is_string(t.get("hidden_activation"), "gelu_pytorch_tanh") {
            return Err(Error::UnsupportedAssistantGeometry);
        }
        if let Some(v) = t.get("final_logit_softcapping") {
            if !v.is_null() {
                return Err(Error::UnsupportedAssistantGeometry);
            }
        }
        if number(t, "rms_norm_eps")? != 1e-6 {
            return Err(Error::UnsupportedAssistantGeometry);
        }
        let ropes = t
            .get("rope_parameters")
            .and_then(Value::as_object)
            .ok_or(Error::BadDraftConfig)?;
        rope(
            ropes,
            "sliding_attention",
            "default",
            cfg::SLIDING_THETA,
            None,
        )?;
        rope(
            ropes,
            "full_attention",
            "proportional",
            cfg::GLOBAL_THETA,
            Some(0.25),
        )?;
        let kinds = t
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or(Error::BadDraftConfig)?;
        if kinds.len() != c.layers as usize {
            return Err(Error::BadDraftConfig);
        }
        for (i, k) in kinds.iter().enumerate() {
            c.sliding[i] = is_string(Some(k), "sliding_attention");
            if !c.sliding[i] && !is_string(Some(k), "full_attention") {
                return Err(Error::UnsupportedAssistantGeometry);
            }
        }
        c.glue = Geometry {
            name: "assistant",
            hidden: c.hidden as usize,
            layers: c.layers as usize,
            intermediate: c.intermediate as usize,
            query_heads: c.heads as usize,
            sliding_kv_heads: geo.sliding_kv_heads,
            global_kv_heads: geo.global_kv_heads,
            ..Geometry::DEFAULT
        };
        Ok(c)
    }

    /// Layer `i`'s head dim: the target's sliding or global one.
    ///
    /// Upstream: `assistant_weights.zig:91  pub fn headDim`.
    #[must_use]
    pub fn head_dim(&self, i: usize) -> usize {
        if self.sliding[i] {
            cfg::SLIDING_DIM
        } else {
            cfg::GLOBAL_DIM
        }
    }

    /// The shape tensor `name` must have, or null for a tensor the assistant
    /// does not read.
    ///
    /// Upstream: `assistant_weights.zig:96  pub fn expected`.
    #[must_use]
    pub fn expected(&self, geo: &Geometry, name: &str) -> Option<[usize; 2]> {
        let hid = self.hidden as usize;
        if name == "pre_projection.weight" {
            return Some([hid, 2 * geo.hidden]);
        }
        if name == "post_projection.weight" {
            return Some([geo.hidden, hid]);
        }
        if name == "model.embed_tokens.weight" {
            return Some([cfg::VOCAB, hid]);
        }
        if name == "model.norm.weight" {
            return Some([hid, 1]);
        }
        let rest = name.strip_prefix("model.layers.")?;
        let dot = rest.find('.')?;
        let i: usize = rest[..dot].parse().ok()?;
        if i >= self.layers as usize {
            return None;
        }
        let q = self.heads as usize * self.head_dim(i);
        let shapes: [(&str, [usize; 2]); 11] = [
            ("self_attn.q_proj.weight", [q, hid]),
            ("self_attn.o_proj.weight", [hid, q]),
            ("self_attn.q_norm.weight", [self.head_dim(i), 1]),
            ("mlp.gate_proj.weight", [self.intermediate as usize, hid]),
            ("mlp.up_proj.weight", [self.intermediate as usize, hid]),
            ("mlp.down_proj.weight", [hid, self.intermediate as usize]),
            ("input_layernorm.weight", [hid, 1]),
            ("post_attention_layernorm.weight", [hid, 1]),
            ("pre_feedforward_layernorm.weight", [hid, 1]),
            ("post_feedforward_layernorm.weight", [hid, 1]),
            ("layer_scalar", [1, 1]),
        ];
        let leaf = &rest[dot + 1..];
        shapes
            .iter()
            .find(|(name, _)| *name == leaf)
            .map(|(_, shape)| *shape)
    }
}

/// Whether `bytes` holds a Gemma 4 assistant (its config's model_type names
/// one), not a DFlash drafter.
///
/// Upstream: `assistant_weights.zig:122  pub fn isAssistant`.
///
/// # Errors
/// [`Error::BadDraftConfig`] for malformed JSON.
pub fn is_assistant(bytes: &[u8]) -> Result<bool, Error> {
    type_is_assistant(bytes)
}

fn type_is_assistant(bytes: &[u8]) -> Result<bool, Error> {
    let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadDraftConfig)?;
    let t = parsed
        .as_object()
        .and_then(|o| o.get("model_type"))
        .and_then(Value::as_str);
    Ok(t.is_some_and(|t| t.starts_with("gemma4") && t.ends_with("assistant")))
}

fn is_string(v: Option<&Value>, expected: &str) -> bool {
    v.and_then(Value::as_str) == Some(expected)
}

fn is_true(o: &Map<String, Value>, key: &str) -> bool {
    o.get(key).and_then(Value::as_bool) == Some(true)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<i64, Error> {
    o.get(key)
        .and_then(Value::as_i64)
        .ok_or(Error::BadDraftConfig)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let v = o.get(key).ok_or(Error::BadDraftConfig)?;
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadDraftConfig),
        _ => Err(Error::BadDraftConfig),
    }
}

fn rope(
    o: &Map<String, Value>,
    kind: &str,
    kind_type: &str,
    theta: f64,
    partial: Option<f64>,
) -> Result<(), Error> {
    let r = o
        .get(kind)
        .and_then(Value::as_object)
        .ok_or(Error::BadDraftConfig)?;
    if !is_string(r.get("rope_type"), kind_type)
        || number(r, "rope_theta")? != theta
    {
        return Err(Error::UnsupportedAssistantRotary);
    }
    if let Some(p) = partial {
        if number(r, "partial_rotary_factor")? != p {
            return Err(Error::UnsupportedAssistantRotary);
        }
    }
    Ok(())
}

/// Python's lane_qmm.split_k: K slices fixed by the weight's shape, so every
/// window width keeps one summation order (upstream `weights.zig:87`).
#[must_use]
pub fn reference_split(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(32);
    let mut sk: usize = 1;
    while sk < 8 && tiles * sk < 1024 && (k / 64) / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

/// The split each shape streams fastest at on one row (upstream
/// `weights.zig:95  splitK`).
#[must_use]
pub fn split_k(geo: &Geometry, n: usize, k: usize) -> usize {
    if k == geo.hidden && n >= 2 * geo.intermediate {
        return 8;
    }
    if n == geo.hidden {
        return 4;
    }
    reference_split(n, k)
}

/// The reg kernel's widths: 4/5/6-bit g64 (upstream `weights.zig:33  reg`).
#[must_use]
pub fn reg(x: &Linear) -> bool {
    let bits_ok = x.bits == 4 || x.bits == 5 || x.bits == 6;
    x.group == crate::widths::GROUP && x.n % 32 == 0 && bits_ok
}

#[cfg(all(test, target_os = "macos"))]
fn lane_layout<'a>(geo: &Geometry, x: &Linear) -> tensorfold_core::lane_projection::Layout<'a> {
    let is_reg = reg(x);
    tensorfold_core::lane_projection::Layout {
        n: x.n,
        k: x.k,
        format: tensorfold_core::lane_projection::Format {
            bits: x.bits,
            group: x.group as usize,
        },
        sk: split_k(geo, x.n, x.k),
        precompute_sums: is_reg,
        reg: is_reg,
        y_stride: x.y_stride,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, UNIFIED12B};

    const FIXTURE: &str = include_str!("../fixtures/assistant_config.json");

    fn edited(from: &str, to: &str) -> Vec<u8> {
        assert!(FIXTURE.contains(from), "missing {from:?}");
        FIXTURE.replace(from, to).into_bytes()
    }

    /// Mirrors assistant_weights.zig:228.
    #[test]
    fn the_12bs_assistant_is_admitted_against_the_12b_with_the_targets_key_heads() {
        let c = Config::parse(FIXTURE.as_bytes(), &UNIFIED12B).unwrap();
        assert_eq!(4, c.layers);
        assert!(c.sliding[0] && c.sliding[2] && !c.sliding[3]);
        assert_eq!(8, c.glue.sliding_kv_heads);
        assert_eq!(1, c.glue.global_kv_heads);
        assert_eq!(1024, c.glue.hidden);
        assert_eq!(512, c.head_dim(3));
    }

    /// Mirrors assistant_weights.zig:238.
    #[test]
    fn an_assistant_for_another_target_or_layout_is_refused_by_name() {
        assert_eq!(
            Config::parse(FIXTURE.as_bytes(), &DENSE31B).unwrap_err(),
            Error::AssistantForAnotherTarget
        );
        let cases: [(&str, &str, Error); 9] = [
            (
                "\"use_ordered_embeddings\": false",
                "\"use_ordered_embeddings\": true",
                Error::AssistantOrderedEmbeddingsNotServed,
            ),
            (
                "\"backbone_hidden_size\": 3840",
                "\"backbone_hidden_size\": 5376",
                Error::AssistantForAnotherTarget,
            ),
            (
                "\"model_type\": \"gemma4_unified_assistant\"",
                "\"model_type\": \"gemma4_assistant\"",
                Error::UnsupportedAssistantType,
            ),
            (
                "\"num_key_value_heads\": 8",
                "\"num_key_value_heads\": 16",
                Error::AssistantForAnotherTarget,
            ),
            (
                "\"final_logit_softcapping\": null",
                "\"final_logit_softcapping\": 30.0",
                Error::UnsupportedAssistantGeometry,
            ),
            (
                "\"hidden_size\": 1024",
                "\"hidden_size\": 2048",
                Error::UnsupportedAssistantGeometry,
            ),
            (
                "\"num_kv_shared_layers\": 4",
                "\"num_kv_shared_layers\": 2",
                Error::UnsupportedAssistantGeometry,
            ),
            (
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 1000.0",
                Error::UnsupportedAssistantRotary,
            ),
            (
                "\"tie_word_embeddings\": true,\n  \"transformers",
                "\"quantization\": {\"bits\": 4, \"group_size\": 64},\n  \"transformers",
                Error::UnsupportedAssistantQuantization,
            ),
        ];
        for (from, to, want) in cases {
            let bytes = edited(from, to);
            assert_eq!(
                Config::parse(&bytes, &UNIFIED12B).unwrap_err(),
                want,
                "edit {from:?} -> {to:?}"
            );
        }
    }

    /// Mirrors assistant_weights.zig:259.
    #[test]
    fn a_drafter_directory_is_the_assistants_by_its_model_type() {
        assert!(is_assistant(FIXTURE.as_bytes()).unwrap());
        assert!(is_assistant(br#"{"model_type":"gemma4_assistant"}"#).unwrap());
        assert!(
            !is_assistant(
                br#"{"architectures":["DFlashDraftModel"],"model_type":"qwen3"}"#
            )
            .unwrap()
        );
        assert!(!is_assistant(br#"{"architectures":["DFlashDraftModel"]}"#).unwrap());
    }

    /// Mirrors assistant_weights.zig:267.
    #[test]
    fn the_stock_checkpoints_tensors_are_the_shapes_the_assistant_reads_and_others_are_unknown() {
        let c = Config::parse(FIXTURE.as_bytes(), &UNIFIED12B).unwrap();
        let g = UNIFIED12B;
        let cases: [(&str, [usize; 2]); 14] = [
            ("model.embed_tokens.weight", [262144, 1024]),
            ("pre_projection.weight", [1024, 7680]),
            ("post_projection.weight", [3840, 1024]),
            ("model.norm.weight", [1024, 1]),
            ("model.layers.0.self_attn.q_proj.weight", [4096, 1024]),
            ("model.layers.3.self_attn.q_proj.weight", [8192, 1024]),
            ("model.layers.0.self_attn.o_proj.weight", [1024, 4096]),
            ("model.layers.3.self_attn.o_proj.weight", [1024, 8192]),
            ("model.layers.2.self_attn.q_norm.weight", [256, 1]),
            ("model.layers.3.self_attn.q_norm.weight", [512, 1]),
            ("model.layers.1.mlp.gate_proj.weight", [8192, 1024]),
            ("model.layers.1.mlp.down_proj.weight", [1024, 8192]),
            (
                "model.layers.3.post_feedforward_layernorm.weight",
                [1024, 1],
            ),
            ("model.layers.3.layer_scalar", [1, 1]),
        ];
        for (name, shape) in cases {
            assert_eq!(Some(shape), c.expected(&g, name), "{name}");
        }
        for name in [
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.4.layer_scalar",
            "lm_head.weight",
            "model.token_ordering",
        ] {
            assert_eq!(None, c.expected(&g, name), "{name}");
        }
    }

    /// Mirrors assistant_weights.zig:284. The lane layout lives in the
    /// macOS-gated core lane_projection module.
    #[cfg(target_os = "macos")]
    #[test]
    fn every_assistant_linear_fits_the_reg_lane_layout_at_the_targets_splits() {
        let c = Config::parse(FIXTURE.as_bytes(), &UNIFIED12B).unwrap();
        let g = UNIFIED12B;
        let mut shapes: Vec<[usize; 2]> = Vec::new();
        for name in [
            "pre_projection.weight",
            "post_projection.weight",
            "model.embed_tokens.weight",
        ] {
            shapes.push(c.expected(&g, name).unwrap());
        }
        for i in 0..c.layers as usize {
            let q = c.heads as usize * c.head_dim(i);
            for s in [
                [q, c.hidden as usize],
                [c.hidden as usize, q],
                [2 * c.intermediate as usize, c.hidden as usize],
                [c.hidden as usize, c.intermediate as usize],
            ] {
                shapes.push(s);
            }
        }
        for s in shapes {
            let linear = Linear {
                n: s[0],
                k: s[1],
                bits: crate::widths::FAST.bits,
                group: crate::widths::FAST.group,
                y_stride: None,
            };
            lane_layout(&g, &linear).validate().unwrap();
        }
    }
}
