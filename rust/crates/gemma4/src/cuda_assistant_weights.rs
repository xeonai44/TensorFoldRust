//! Gemma 4's MTP assistant weights on CUDA: the host config admission
//! (12B unified and 31B assistant types), the shared 4-bit group quantizer
//! and the leftover-tensor refusal.
//!
//! Port of the host half of `zig/src/families/gemma4/cuda_assistant_weights.zig`
//! (357 lines): `Config::{parse, headDim}`, `isAssistant`, `quantizeGroup` and
//! `refuseLeftovers`. The CUDA `Loader`/`Weights` buffers and kernels stay
//! device-bound gaps (the Metal twin lives in `assistant_weights.rs`).

use crate::config::{self as cfg, Geometry};
use crate::dflash_weights;
use serde_json::{Map, Value};
use tensorfold_core::checkpoint::Checkpoint;

pub use crate::assistant_weights::Error;

/// Layers an admitted assistant has at most.
///
/// Upstream: `cuda_assistant_weights.zig:11  pub const max_layers`.
pub const MAX_LAYERS: usize = 8;

/// Stock sizes of google/gemma-4-12B-it-assistant and -31B-it-assistant
/// (query heads follow the target): hidden, layers, intermediate.
const STOCK: (usize, usize, usize) = (1024, 4, 8192);

/// Each stock assistant's model type with its text config's: the 12B's
/// unified pair and the 31B's.
const TYPES: [(&str, &str); 2] = [
    ("gemma4_unified_assistant", "gemma4_unified_text"),
    ("gemma4_assistant", "gemma4_text"),
];

/// The admitted assistant's sizes and layer kinds (`cuda_assistant_weights.zig:17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    /// Each layer's kind: true for a sliding layer (the target's last sliding
    /// cache), false for a full one.
    pub sliding: [bool; MAX_LAYERS],
}

impl Config {
    /// Layer `i`'s head dim: the target's sliding or global one.
    ///
    /// Upstream: `cuda_assistant_weights.zig:30  pub fn headDim`.
    #[must_use]
    pub fn head_dim(&self, i: usize) -> usize {
        if self.sliding[i] {
            cfg::SLIDING_DIM
        } else {
            cfg::GLOBAL_DIM
        }
    }

    /// Admission as Metal's `assistant_weights.Config.parse`, refusal for
    /// refusal, but accepting both stock assistant types and requiring the
    /// target's query heads.
    ///
    /// Upstream: `cuda_assistant_weights.zig:33  pub fn parse`.
    ///
    /// # Errors
    /// The assistant config refusals named by [`Error`].
    pub fn parse(bytes: &[u8], geo: &Geometry) -> Result<Config, Error> {
        let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadDraftConfig)?;
        let o = parsed.as_object().ok_or(Error::BadDraftConfig)?;
        let text_type =
            text_type(o.get("model_type")).ok_or(Error::UnsupportedAssistantType)?;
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
        if !is_string(t.get("model_type"), text_type) {
            return Err(Error::BadDraftConfig);
        }
        let layers = usize::try_from(integer(t, "num_hidden_layers")?)
            .map_err(|_| Error::BadDraftConfig)?;
        let hidden =
            usize::try_from(integer(t, "hidden_size")?).map_err(|_| Error::BadDraftConfig)?;
        let intermediate =
            usize::try_from(integer(t, "intermediate_size")?).map_err(|_| Error::BadDraftConfig)?;
        let heads =
            usize::try_from(integer(t, "num_attention_heads")?).map_err(|_| Error::BadDraftConfig)?;
        let mut c = Config {
            layers,
            hidden,
            intermediate,
            heads,
            sliding: [true; MAX_LAYERS],
        };
        if c.hidden != STOCK.0
            || c.layers != STOCK.1
            || c.intermediate != STOCK.2
            || c.heads != geo.query_heads
        {
            return Err(Error::UnsupportedAssistantGeometry);
        }
        if integer(t, "num_key_value_heads")? != geo.sliding_kv_heads as i64
            || integer(t, "num_global_key_value_heads")? != geo.global_kv_heads as i64
        {
            return Err(Error::AssistantForAnotherTarget);
        }
        if integer(t, "num_kv_shared_layers")? != c.layers as i64 {
            return Err(Error::UnsupportedAssistantGeometry);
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
        if kinds.len() != c.layers {
            return Err(Error::BadDraftConfig);
        }
        for (i, k) in kinds.iter().enumerate() {
            c.sliding[i] = is_string(Some(k), "sliding_attention");
            if !c.sliding[i] && !is_string(Some(k), "full_attention") {
                return Err(Error::UnsupportedAssistantGeometry);
            }
        }
        Ok(c)
    }
}

/// The text config's model type that goes with assistant type `v`, or null
/// for a type not served.
///
/// Upstream: `cuda_assistant_weights.zig:66  fn textType`.
fn text_type(v: Option<&Value>) -> Option<&'static str> {
    TYPES
        .iter()
        .find(|(assistant, _)| is_string(v, assistant))
        .map(|(_, text)| *text)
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
    if !is_string(r.get("rope_type"), kind_type) || number(r, "rope_theta")? != theta {
        return Err(Error::UnsupportedAssistantRotary);
    }
    if let Some(p) = partial {
        if number(r, "partial_rotary_factor")? != p {
            return Err(Error::UnsupportedAssistantRotary);
        }
    }
    Ok(())
}

/// Whether `bytes` holds a Gemma 4 assistant (its config's model_type names
/// one).
///
/// Upstream: `cuda_assistant_weights.zig:103  pub fn isAssistant`.
///
/// # Errors
/// [`Error::BadDraftConfig`] for malformed JSON.
pub fn is_assistant(bytes: &[u8]) -> Result<bool, Error> {
    crate::assistant_weights::is_assistant(bytes)
}

/// A group of 64 bf16 values as MLX quantizes it to 4 bits. Upstream's CUDA
/// module repeats Metal's `dflash_weights.quantizeGroup`; the port shares the
/// single faithful implementation.
///
/// Upstream: `cuda_assistant_weights.zig:115  fn quantizeGroup`.
pub fn quantize_group(x: &[u16; 64], words: &mut [u32; 8], scale: &mut u16, bias: &mut u16) {
    dflash_weights::quantize_group(x, words, scale, bias);
}

/// `ck` names `get`/`expect` never took, refused with `err` (up to five named
/// by core `Checkpoint::unused`).
///
/// Upstream: `cuda_assistant_weights.zig:280  pub fn refuseLeftovers`.
///
/// # Errors
/// `err` when any checkpoint tensor was not taken.
pub fn refuse_leftovers<E>(ck: &Checkpoint, err: E) -> Result<(), E> {
    if ck.unused() != 0 {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, UNIFIED12B};
    use std::path::PathBuf;
    use tensorfold_core::checkpoint_fixture::{self, Entry};
    use tensorfold_core::DType;

    const FIXTURE_12B: &str = include_str!("../fixtures/assistant_config.json");
    const FIXTURE_31B: &str = include_str!("../fixtures/assistant_31b_config.json");

    /// Mirrors `cuda_assistant_weights.zig:292`: the 12B's assistant is admitted
    /// against the 12B, and refused against the 31B.
    #[test]
    fn the_12bs_assistant_is_admitted_against_the_12b_and_refused_against_the_31b() {
        let c = Config::parse(FIXTURE_12B.as_bytes(), &UNIFIED12B).unwrap();
        assert_eq!(4, c.layers);
        assert!(c.sliding[0] && c.sliding[2] && !c.sliding[3]);
        assert_eq!(cfg::GLOBAL_DIM, c.head_dim(3));
        assert_eq!(
            Config::parse(FIXTURE_12B.as_bytes(), &DENSE31B),
            Err(Error::AssistantForAnotherTarget)
        );
    }

    /// Mirrors `cuda_assistant_weights.zig:300`: the 31B's assistant is admitted
    /// against the 31B with its 32 query heads, and refused against the 12B.
    #[test]
    fn the_31bs_assistant_is_admitted_against_the_31b_with_its_32_query_heads_and_refused_against_the_12b()
    {
        let c = Config::parse(FIXTURE_31B.as_bytes(), &DENSE31B).unwrap();
        assert_eq!(32, c.heads);
        assert!(c.sliding[0] && c.sliding[2] && !c.sliding[3]);
        assert_eq!(cfg::GLOBAL_DIM, c.head_dim(3));
        assert_eq!(
            Config::parse(FIXTURE_31B.as_bytes(), &UNIFIED12B),
            Err(Error::AssistantForAnotherTarget)
        );
        assert!(is_assistant(FIXTURE_31B.as_bytes()).unwrap());
    }

    /// Mirrors `cuda_assistant_weights.zig:308`: an assistant of another type,
    /// with a mismatched text type or with other query heads than its target
    /// is refused.
    #[test]
    fn an_assistant_of_another_type_a_mismatched_text_type_or_other_query_heads_is_refused() {
        let cases: [(&str, &str, Error); 3] = [
            (
                "\"model_type\": \"gemma4_assistant\"",
                "\"model_type\": \"gemma4_other\"",
                Error::UnsupportedAssistantType,
            ),
            (
                "\"model_type\": \"gemma4_text\"",
                "\"model_type\": \"gemma4_unified_text\"",
                Error::BadDraftConfig,
            ),
            (
                "\"num_attention_heads\": 32",
                "\"num_attention_heads\": 16",
                Error::UnsupportedAssistantGeometry,
            ),
        ];
        for (from, to, want) in cases {
            assert_eq!(1, FIXTURE_31B.matches(from).count(), "{from}");
            let edited = FIXTURE_31B.replace(from, to);
            assert_eq!(
                Config::parse(edited.as_bytes(), &DENSE31B),
                Err(want),
                "edit {from:?} -> {to:?}"
            );
        }
    }

    /// Mirrors `cuda_assistant_weights.zig:324`: a group quantizes as MLX's
    /// affine 4-bit, every value within half a step.
    #[test]
    fn a_group_quantizes_as_mlxs_affine_4_bit_every_value_within_half_a_step() {
        let mut x = [0u16; 64];
        for (i, v) in x.iter_mut().enumerate() {
            *v = dflash_weights::f32_to_bf16(i as f32 * 0.03 - 0.7);
        }
        let mut words = [0u32; 8];
        let mut scale = 0u16;
        let mut bias = 0u16;
        quantize_group(&x, &mut words, &mut scale, &mut bias);
        let s = dflash_weights::bf16_to_f32(scale);
        let b = dflash_weights::bf16_to_f32(bias);
        for (i, &v) in x.iter().enumerate() {
            let q = ((words[i / 8] >> ((i % 8) * 4)) & 0xF) as f32;
            assert!((q * s + b - dflash_weights::bf16_to_f32(v)).abs() <= s.abs() * 0.51);
        }
    }

    /// Mirrors `cuda_assistant_weights.zig:337`: a stray assistant tensor
    /// refuses; a complete directory loads.
    #[test]
    fn a_stray_assistant_tensor_refuses_and_a_complete_directory_loads() {
        let dir: PathBuf = std::env::temp_dir().join(format!(
            "tf-gemma4-cuda-assistant-{}-{}",
            std::process::id(),
            std::line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let data: [u16; 4] = [0x3f80; 4];
        let mut bytes = [0u8; 8];
        for (i, v) in data.iter().enumerate() {
            bytes[i * 2..][..2].copy_from_slice(&v.to_le_bytes());
        }
        let entries = [
            Entry {
                name: "model.norm.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
            Entry {
                name: "model.stray.weight",
                dtype: "BF16",
                shape: &[4],
                bytes: &bytes,
            },
        ];
        checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        ck.expect("model.norm.weight", DType::BF16, &[4]).unwrap();
        assert_eq!(
            refuse_leftovers(&ck, "UnusedAssistantTensors"),
            Err("UnusedAssistantTensors")
        );
        ck.expect("model.stray.weight", DType::BF16, &[4]).unwrap();
        assert_eq!(refuse_leftovers(&ck, "UnusedAssistantTensors"), Ok(()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
