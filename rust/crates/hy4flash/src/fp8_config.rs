//! Hy4-flash's dimensions, quantization and DFly2 admission from `config.json`.
//!
//! Port of `zig/src/families/hy4_flash/fp8/config.zig` (506 lines). The
//! `eos_ids.resolve`/`merge` walks from `core/tokenizer/eos.zig` are mirrored
//! locally with the upstream `served` policy (root EOS, then `text_config`'s,
//! then generation_config's; deduplicated and bounded by the declared vocab).
//! `Config.read` returns explicit I/O errors; upstream logs the refusal reason
//! and the caller may print [`Why::text`].
#![allow(non_upper_case_globals)]

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value};

use crate::dfly_config::{self, LayerKind, TargetConfig};

pub const max_layers: usize = 64;
pub const max_eos: usize = 4;
/// Engram memories: layers carrying one, n-gram orders (2..3) and hash heads an order.
pub const engram_layers: usize = 4;
pub const engram_orders: usize = 2;
pub const engram_heads_per_order: usize = 8;
pub const engram_heads: usize = engram_orders * engram_heads_per_order;

/// The config's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotHy4Flash,
    UnsupportedQuantization,
    UnsupportedLayout,
    UnsupportedRope,
    UnsupportedEngram,
    UnsupportedRouting,
    UnsupportedLayer,
    UnsupportedShapes,
    UnsupportedDraftConfig,
    UnsupportedWorld,
    SplitNotOnBlocks,
    BadEos,
    TooManyEos,
    Json,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadConfig => "BadConfig",
            Error::NotHy4Flash => "NotHy4Flash",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnsupportedLayout => "UnsupportedLayout",
            Error::UnsupportedRope => "UnsupportedRope",
            Error::UnsupportedEngram => "UnsupportedEngram",
            Error::UnsupportedRouting => "UnsupportedRouting",
            Error::UnsupportedLayer => "UnsupportedLayer",
            Error::UnsupportedShapes => "UnsupportedShapes",
            Error::UnsupportedDraftConfig => "UnsupportedDraftConfig",
            Error::UnsupportedWorld => "UnsupportedWorld",
            Error::SplitNotOnBlocks => "SplitNotOnBlocks",
            Error::BadEos => "BadEos",
            Error::TooManyEos => "TooManyEos",
            Error::Json => "Json",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Why a check refused the checkpoint, kept for the caller's log line.
///
/// Upstream: `config.zig:12  pub const Why`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Upstream: `config.zig:16  Why.set`.
    pub fn set(&mut self, message: String) {
        self.text = message;
    }

    /// Upstream: `config.zig:22  Why.text`.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.text.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

/// The attention a layer runs: keys the compressed indexer recalls, or a sliding window.
///
/// Upstream: `config.zig:27  pub const Attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Indexed,
    Sliding,
}

/// One attention kind's head geometry (gated MLA: query/key nope + rope columns, value width).
///
/// Upstream: `config.zig:30  pub const Heads`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heads {
    pub count: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
    pub theta: f64,
}

/// Upstream: `config.zig:32  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub max_positions: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub indexed: Heads,
    pub sliding: Heads,
    pub window: usize,
    pub kind: [Attention; max_layers],
    pub dense: [bool; max_layers],
    pub dense_width: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub latent: usize,
    pub shared_width: usize,
    pub routed_scale: f32,
    pub swiglu_limit: f32,
    pub norm_topk: bool,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub eps: f32,
    pub mrope: [usize; 3],
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_ratio: usize,
    pub index_groups: usize,
    pub engram_ids: [u32; engram_layers],
    pub engram_sizes: [[u64; engram_heads]; engram_layers],
    pub engram_dim: usize,
    pub engram_pad: u32,
    pub engram_seed: u64,
    pub engram_map: usize,
    pub engram_fp8_embedding: bool,
    pub image_start_token: u32,
    pub image_token: u32,
    pub image_end_token: u32,
    pub image_newline_token: u32,
    pub video_token: u32,
    pub vision: bool,
    pub dfly_layers: usize,
    pub eos: [u32; max_eos],
    pub eos_count: usize,
}

impl Default for Config {
    /// Port-added: released Hy4-flash geometry (matches
    /// `fp8/fixtures/config.json`); `parse` is the authoritative loader.
    fn default() -> Self {
        Config {
            layers: 42,
            hidden: 3072,
            vocab: 120_832,
            max_positions: 1_048_576,
            q_lora: 1024,
            kv_lora: 512,
            indexed: Heads {
                count: 32,
                nope: 192,
                rope: 64,
                v: 256,
                theta: 10_000_000.0,
            },
            sliding: Heads {
                count: 64,
                nope: 192,
                rope: 64,
                v: 256,
                theta: 10_000.0,
            },
            window: 512,
            kind: [Attention::Sliding; max_layers],
            dense: [false; max_layers],
            dense_width: 13_824,
            experts: 512,
            top_k: 16,
            expert_width: 1536,
            latent: 1536,
            shared_width: 1536,
            routed_scale: 3.998,
            swiglu_limit: 10.0,
            norm_topk: true,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            eps: 1e-5,
            mrope: [0; 3],
            index_heads: 16,
            index_dim: 128,
            index_ratio: 4,
            index_groups: 512,
            engram_ids: [2, 12, 22, 32],
            engram_sizes: [[0; engram_heads]; engram_layers],
            engram_dim: 96,
            engram_pad: 120_002,
            engram_seed: 0,
            engram_map: 120_818,
            engram_fp8_embedding: true,
            image_start_token: 0,
            image_token: 120_120,
            image_end_token: 0,
            image_newline_token: 0,
            video_token: 120_124,
            vision: false,
            dfly_layers: 0,
            eos: [0; max_eos],
            eos_count: 0,
        }
    }
}

impl Config {
    /// Upstream: `config.zig:74  Config.heads`.
    #[must_use]
    pub fn heads(&self, layer: usize) -> Heads {
        if self.kind[layer] == Attention::Indexed {
            self.indexed
        } else {
            self.sliding
        }
    }

    /// Keys an indexed query attends at most: its recalled groups' tokens.
    ///
    /// Upstream: `config.zig:79  Config.recall`.
    #[must_use]
    pub fn recall(&self) -> usize {
        self.index_groups * self.index_ratio
    }

    /// Whether 0-based layer `layer` carries an Engram memory, and which of the four.
    ///
    /// Upstream: `config.zig:84  Config.engramSlot`.
    #[must_use]
    pub fn engram_slot(&self, layer: usize) -> Option<usize> {
        self.engram_ids
            .iter()
            .position(|&id| id == u32::try_from(layer + 1).ok().unwrap_or(u32::MAX))
    }

    /// Upstream: `config.zig:90  Config.isEos`.
    #[must_use]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    /// Whether a token position contributes zero Engram residual (padding, image or video placeholders).
    ///
    /// Upstream: `config.zig:96  Config.isEngramMasked`.
    #[must_use]
    pub fn is_engram_masked(&self, token: u32) -> bool {
        token == self.engram_pad || token == self.image_token || token == self.video_token
    }

    /// End tokens from generation_config.json's text, after config.json's own.
    ///
    /// Upstream: `config.zig:101  Config.addEos`.
    ///
    /// # Errors
    /// `BadEos` when the document is not an object or an id is invalid;
    /// `TooManyEos` past four ids.
    pub fn add_eos(&mut self, generation: &str) -> Result<(), Error> {
        let parsed: Value = serde_json::from_str(generation).map_err(|_| Error::Json)?;
        if !parsed.is_object() {
            return Err(Error::BadEos);
        }
        let ids = merge_eos(&self.eos[..self.eos_count], &parsed, self.vocab)?;
        set_eos(self, &ids)
    }

    /// `dir`/config.json, checked for the family's shapes, and generation_config.json's end tokens when present.
    ///
    /// Upstream: `config.zig:111  Config.read`. Reads at most 4 MiB of
    /// config.json and 1 MiB of generation_config.json like upstream's limits.
    ///
    /// # Errors
    /// I/O errors, JSON errors, or the first config refusal (with `why` filled).
    pub fn read(dir: &Path, why: &mut Why) -> Result<Config, Error> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|_| Error::Io)?;
        if bytes.len() > (1 << 22) {
            return Err(Error::Io);
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| Error::Json)?;
        // a ModelOpt NVFP4 build names its quantization in hf_quant_config.json (checked by Stored.read), not here
        let nvfp4 = dir.join("hf_quant_config.json").exists();
        let mut c = parse_as(text, nvfp4, why)?;
        check_shapes(&c, why)?;
        let generation_path = dir.join("generation_config.json");
        match std::fs::read(&generation_path) {
            Ok(generation_bytes) => {
                if generation_bytes.len() > (1 << 20) {
                    return Err(Error::Io);
                }
                let generation_text = std::str::from_utf8(&generation_bytes).map_err(|_| Error::Json)?;
                c.add_eos(generation_text)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return Err(Error::Io),
        }
        Ok(c)
    }
}

fn obj_of(v: &Value) -> Option<&Map<String, Value>> {
    v.as_object()
}

fn int(obj: &Map<String, Value>, key: &str, why: &mut Why) -> Result<usize, Error> {
    let Some(v) = obj.get(key) else {
        why.set(format!("config.json's text_config has no {key}"));
        return Err(Error::BadConfig);
    };
    let Some(n) = v.as_i64() else {
        why.set(format!("config.json's {key} is not a positive integer"));
        return Err(Error::BadConfig);
    };
    if n <= 0 {
        why.set(format!("config.json's {key} is not a positive integer"));
        return Err(Error::BadConfig);
    }
    usize::try_from(n).map_err(|_| Error::BadConfig)
}

fn number(obj: &Map<String, Value>, key: &str, why: &mut Why) -> Result<f64, Error> {
    let Some(v) = obj.get(key) else {
        why.set(format!("config.json's text_config has no {key}"));
        return Err(Error::BadConfig);
    };
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadConfig),
        _ => {
            why.set(format!("config.json's {key} is not a number"));
            Err(Error::BadConfig)
        }
    }
}

fn flag(obj: &Map<String, Value>, key: &str, default: bool) -> Result<bool, Error> {
    match obj.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(Error::BadConfig),
    }
}

fn is_string(v: Option<&Value>, want: &str) -> bool {
    matches!(v, Some(Value::String(s)) if s == want)
}

fn opt_token(obj: &Map<String, Value>, key: &str, default: u32) -> Result<u32, Error> {
    let Some(v) = obj.get(key) else {
        return Ok(default);
    };
    let Some(n) = v.as_i64() else {
        return Err(Error::BadConfig);
    };
    if n < 0 || n > i64::from(u32::MAX) {
        return Err(Error::BadConfig);
    }
    u32::try_from(n).map_err(|_| Error::BadConfig)
}

fn set_eos(c: &mut Config, ids: &[u32]) -> Result<(), Error> {
    if ids.len() > max_eos {
        return Err(Error::TooManyEos);
    }
    c.eos = [0; max_eos];
    c.eos[..ids.len()].copy_from_slice(ids);
    c.eos_count = ids.len();
    Ok(())
}

/// The layer kinds, under either of transformers' spellings of the indexed kind.
///
/// Upstream: `config.zig:215  attention`.
fn attention(s: &str) -> Option<Attention> {
    match s {
        "deepseek_sparse_attention" | "indexed_attention" => Some(Attention::Indexed),
        "sliding_attention" => Some(Attention::Sliding),
        _ => None,
    }
}

/// Plain RoPE of one attention kind: its theta and M-RoPE sections.
///
/// Upstream: `config.zig:223  rope`.
fn rope(text: &Map<String, Value>, kind: Attention, mrope: &mut [usize; 3], why: &mut Why) -> Result<f64, Error> {
    let Some(params) = text.get("rope_parameters") else {
        why.set("config.json has no rope_parameters".to_owned());
        return Err(Error::BadConfig);
    };
    let Some(params) = obj_of(params) else {
        return Err(Error::BadConfig);
    };
    let keys: &[&str] = if kind == Attention::Indexed {
        &["indexed_attention", "deepseek_sparse_attention"]
    } else {
        &["sliding_attention"]
    };
    let Some(p) = keys.iter().find_map(|k| params.get(*k)) else {
        why.set(format!(
            "rope_parameters has no entry for the {} layers",
            if kind == Attention::Indexed { "indexed" } else { "sliding" }
        ));
        return Err(Error::BadConfig);
    };
    let Some(p) = obj_of(p) else {
        return Err(Error::BadConfig);
    };
    if let Some(t) = p.get("rope_type") {
        if !is_string(Some(t), "default") {
            why.set(format!(
                "rope_parameters asks for {} RoPE on the {} layers; Hy4-flash runs the default kind",
                t,
                if kind == Attention::Indexed { "indexed" } else { "sliding" }
            ));
            return Err(Error::UnsupportedRope);
        }
    }
    if let Some(m) = p.get("mrope_section") {
        let Some(items) = m.as_array() else {
            return Err(Error::BadConfig);
        };
        if items.len() != 3 {
            return Err(Error::BadConfig);
        }
        for (i, x) in items.iter().enumerate() {
            let Some(n) = x.as_i64() else {
                return Err(Error::BadConfig);
            };
            if n < 0 {
                return Err(Error::BadConfig);
            }
            mrope[i] = usize::try_from(n).map_err(|_| Error::BadConfig)?;
        }
    } else {
        *mrope = [12, 10, 10];
    }
    number(p, "rope_theta", why)
}

/// Hy4's Engram block: four layers of 2- and 3-gram hash heads, eight an order.
///
/// Upstream: `config.zig:253  engram`.
fn engram(c: &mut Config, text: &Map<String, Value>, why: &mut Why) -> Result<(), Error> {
    let Some(ids) = text.get("engram_layer_ids") else {
        why.set("config.json has no engram_layer_ids; this family reads Hy4-flash's Engram memories".to_owned());
        return Err(Error::BadConfig);
    };
    let Some(ids_arr) = ids.as_array() else {
        why.set(format!("engram_layer_ids names 0 layers; Hy4-flash has {engram_layers}"));
        return Err(Error::UnsupportedEngram);
    };
    if ids_arr.len() != engram_layers {
        why.set(format!(
            "engram_layer_ids names {} layers; Hy4-flash has {engram_layers}",
            ids_arr.len()
        ));
        return Err(Error::UnsupportedEngram);
    }
    let max_ngram = int(text, "engram_max_ngram_size", why)?;
    let heads_per = int(text, "engram_n_head_per_ngram", why)?;
    if max_ngram != engram_orders + 1 || heads_per != engram_heads_per_order {
        why.set(format!(
            "Engram n-grams up to {max_ngram}, {heads_per} heads an order: this family hashes 2- and 3-grams, 8 heads each"
        ));
        return Err(Error::UnsupportedEngram);
    }
    c.engram_dim = int(text, "engram_n_embed_per_ngram", why)? / engram_heads_per_order;
    c.engram_fp8_embedding = flag(text, "engram_fp8_embedding", true)?;
    let pad = int(text, "engram_pad_id", why)?;
    c.engram_pad = u32::try_from(pad).map_err(|_| Error::BadConfig)?;
    c.engram_seed = match text.get("engram_seed") {
        None => 0,
        Some(v) => match v.as_i64() {
            Some(n) if n >= 0 => n as u64,
            _ => return Err(Error::BadConfig),
        },
    };
    c.engram_map = if text.contains_key("engram_lookup_table_size") {
        int(text, "engram_lookup_table_size", why)?
    } else {
        120818
    };
    let Some(sizes) = text.get("engram_layer_head_vocab_sizes") else {
        return Err(Error::BadConfig);
    };
    let Some(sizes) = obj_of(sizes) else {
        return Err(Error::BadConfig);
    };
    for (s, v) in ids_arr.iter().enumerate() {
        let Some(id) = v.as_i64() else {
            return Err(Error::BadConfig);
        };
        if id < 1 || id > i64::try_from(c.layers).map_err(|_| Error::BadConfig)? {
            return Err(Error::BadConfig);
        }
        let id_u32 = u32::try_from(id).map_err(|_| Error::BadConfig)?;
        c.engram_ids[s] = id_u32;
        let key = id.to_string();
        let Some(per) = sizes.get(&key) else {
            why.set(format!("engram_layer_head_vocab_sizes has no entry for layer {id}"));
            return Err(Error::BadConfig);
        };
        let Some(per_arr) = per.as_array() else {
            return Err(Error::BadConfig);
        };
        if per_arr.len() != engram_orders {
            return Err(Error::BadConfig);
        }
        for (o, order) in per_arr.iter().enumerate() {
            let Some(order_arr) = order.as_array() else {
                return Err(Error::BadConfig);
            };
            if order_arr.len() != engram_heads_per_order {
                return Err(Error::BadConfig);
            }
            for (h, x) in order_arr.iter().enumerate() {
                let Some(n) = x.as_i64() else {
                    return Err(Error::BadConfig);
                };
                if n <= 0 {
                    return Err(Error::BadConfig);
                }
                c.engram_sizes[s][o * engram_heads_per_order + h] = n as u64;
            }
        }
    }
    Ok(())
}

/// `config.json`'s text of the block-FP8 release; a refusal's reason goes to `why`.
///
/// Upstream: `config.zig:312  pub fn parse`.
///
/// # Errors
/// A malformed document, wrong family, unsupported quantization/layout/rope/
/// routing/layer/Engram/DFly2 metadata, as named in [`Error`].
pub fn parse(json_text: &str, why: &mut Why) -> Result<Config, Error> {
    parse_as(json_text, false, why)
}

/// `config.json`'s text; `nvfp4`: a ModelOpt NVFP4 build, whose config.json carries no quantization_config.
///
/// Upstream: `config.zig:317  pub fn parseAs`.
///
/// # Errors
/// See [`parse`].
pub fn parse_as(json_text: &str, nvfp4: bool, why: &mut Why) -> Result<Config, Error> {
    let parsed: Value = serde_json::from_str(json_text).map_err(|_| Error::Json)?;
    let Some(top) = parsed.as_object() else {
        return Err(Error::BadConfig);
    };
    if !is_string(top.get("model_type"), "hy_v4_flash") {
        why.set(format!(
            "model_type {} is not hy_v4_flash",
            top.get("model_type").unwrap_or(&Value::Null)
        ));
        return Err(Error::NotHy4Flash);
    }
    let Some(tv) = top.get("text_config") else {
        why.set("config.json has no text_config".to_owned());
        return Err(Error::BadConfig);
    };
    let Some(text) = obj_of(tv) else {
        return Err(Error::BadConfig);
    };
    let qv = text.get("quantization_config").or_else(|| top.get("quantization_config"));
    let q = qv.and_then(obj_of);
    let fp8 = match q {
        Some(m) => {
            is_string(m.get("quant_method"), "fp8")
                && (m.get("fmt").is_none() || is_string(m.get("fmt"), "e4m3"))
        }
        None => false,
    };
    let blocks = match q {
        Some(m) => match m.get("weight_block_size") {
            Some(Value::Array(x)) if x.len() == 2 => {
                x[0].as_i64() == Some(128) && x[1].as_i64() == Some(128)
            }
            _ => false,
        },
        None => false,
    };
    if nvfp4 {
        if q.is_some() {
            why.set(
                "an NVFP4 build (hf_quant_config.json) with a quantization_config in config.json: not a ModelOpt export"
                    .to_owned(),
            );
            return Err(Error::UnsupportedQuantization);
        }
    } else if !fp8 || !blocks {
        why.set("Hy4-flash on CUDA reads its block-FP8 release (e4m3, 128 x 128 blocks)".to_owned());
        return Err(Error::UnsupportedQuantization);
    }
    let hidden_act_ok = match text.get("hidden_act") {
        None => true,
        Some(v) => is_string(Some(v), "silu"),
    };
    if !hidden_act_ok || flag(text, "attention_bias", false)? {
        why.set("hidden_act other than silu, or attention biases: not Hy4-flash's layout".to_owned());
        return Err(Error::UnsupportedLayout);
    }
    let layers = int(text, "num_hidden_layers", why)?;
    let hidden = int(text, "hidden_size", why)?;
    let vocab = int(text, "vocab_size", why)?;
    let max_positions = if text.contains_key("max_position_embeddings") {
        int(text, "max_position_embeddings", why)?
    } else {
        1_048_576
    };
    let q_lora = int(text, "q_lora_rank", why)?;
    let kv_lora = int(text, "kv_lora_rank", why)?;
    let indexed = Heads {
        count: int(text, "num_attention_heads", why)?,
        nope: int(text, "qk_nope_head_dim", why)?,
        rope: int(text, "qk_rope_head_dim", why)?,
        v: int(text, "v_head_dim", why)?,
        theta: 0.0,
    };
    let sliding = Heads {
        count: int(text, "swa_num_attention_heads", why)?,
        nope: int(text, "swa_qk_nope_head_dim", why)?,
        rope: int(text, "swa_qk_rope_head_dim", why)?,
        v: int(text, "swa_v_head_dim", why)?,
        theta: 0.0,
    };
    let window = int(text, "sliding_window", why)?;
    let dense_width = int(text, "intermediate_size", why)?;
    let experts = int(text, "n_routed_experts", why)?;
    let top_k = int(text, "num_experts_per_tok", why)?;
    let expert_width = int(text, "moe_intermediate_size", why)?;
    let shared_width = int(text, "moe_intermediate_size", why)?
        * int(text, "n_shared_experts", why)?;
    let routed_scale = number(text, "routed_scaling_factor", why)? as f32;
    let swiglu_limit = number(text, "swiglu_limit", why)? as f32;
    let norm_topk = flag(text, "norm_topk_prob", true)?;
    let hc_mult = int(text, "hc_mult", why)?;
    let hc_eps = number(text, "hc_eps", why)? as f32;
    let hc_magnitude = number(text, "hc_magnitude", why)? as f32;
    let eps = number(text, "rms_norm_eps", why)? as f32;
    let index_heads = int(text, "compressed_indexer_num_attention_heads", why)?;
    let index_dim = int(text, "compressed_indexer_head_dim", why)?;
    let index_ratio = int(text, "compressed_indexer_compress_ratio", why)?;
    let index_groups = int(text, "compressed_indexer_group_topk", why)?;
    let image_start_token = opt_token(top, "image_start_token_id", 120118)?;
    let image_token = opt_token(top, "image_token_id", 120120)?;
    let image_end_token = opt_token(top, "image_end_token_id", 120119)?;
    let image_newline_token = opt_token(top, "image_newline_token_id", 120121)?;
    let video_token = opt_token(top, "video_token_id", 120124)?;
    let vision = top.contains_key("vision_config");
    let dfly_layers = match top.get("dfly_num_hidden_layers") {
        Some(v) => match v.as_i64() {
            Some(n) if n >= 0 => usize::try_from(n).map_err(|_| Error::BadConfig)?,
            _ => 0,
        },
        None => 0,
    };
    let mut c = Config {
        layers,
        hidden,
        vocab,
        max_positions,
        q_lora,
        kv_lora,
        indexed,
        sliding,
        window,
        kind: [Attention::Sliding; max_layers],
        dense: [false; max_layers],
        dense_width,
        experts,
        top_k,
        expert_width,
        latent: 0,
        shared_width,
        routed_scale,
        swiglu_limit,
        norm_topk,
        hc_mult,
        hc_eps,
        hc_magnitude,
        eps,
        mrope: [0; 3],
        index_heads,
        index_dim,
        index_ratio,
        index_groups,
        engram_ids: [0; engram_layers],
        engram_sizes: [[0; engram_heads]; engram_layers],
        engram_dim: 0,
        engram_pad: 0,
        engram_seed: 0,
        engram_map: 0,
        engram_fp8_embedding: true,
        image_start_token,
        image_token,
        image_end_token,
        image_newline_token,
        video_token,
        vision,
        dfly_layers,
        eos: [0; max_eos],
        eos_count: 0,
    };
    if c.layers > max_layers {
        why.set(format!(
            "{} layers; this build holds at most {max_layers}",
            c.layers
        ));
        return Err(Error::BadConfig);
    }
    let latent = text.get("routed_expert_hidden_size");
    let Some(latent_n) = latent.and_then(Value::as_i64) else {
        why.set("routed_expert_hidden_size is not set: this family runs Hy4-flash's latent experts only".to_owned());
        return Err(Error::UnsupportedLayout);
    };
    if latent_n <= 0 {
        why.set("routed_expert_hidden_size is not set: this family runs Hy4-flash's latent experts only".to_owned());
        return Err(Error::UnsupportedLayout);
    }
    c.latent = usize::try_from(latent_n).map_err(|_| Error::BadConfig)?;
    let groups = if text.contains_key("n_group") {
        int(text, "n_group", why)?
    } else {
        1
    };
    let keep = if text.contains_key("topk_group") {
        int(text, "topk_group", why)?
    } else {
        1
    };
    if groups != 1 || keep != 1 {
        why.set(format!(
            "expert groups ({groups}, keeping {keep}): this family routes over one group"
        ));
        return Err(Error::UnsupportedRouting);
    }
    let mut mrope = [0usize; 3];
    let mut mrope_sliding = [0usize; 3];
    c.indexed.theta = rope(text, Attention::Indexed, &mut mrope, why)?;
    c.sliding.theta = rope(text, Attention::Sliding, &mut mrope_sliding, why)?;
    if mrope != mrope_sliding {
        why.set("the two attention kinds' mrope_section differ".to_owned());
        return Err(Error::UnsupportedRope);
    }
    c.mrope = mrope;
    for (key, is_attention) in [("layer_types", true), ("mlp_layer_types", false)] {
        let Some(v) = text.get(key) else {
            why.set(format!("config.json has no {key}"));
            return Err(Error::BadConfig);
        };
        let Some(items) = v.as_array() else {
            why.set(format!("{key} does not name each of the {} layers", c.layers));
            return Err(Error::BadConfig);
        };
        if items.len() != c.layers {
            why.set(format!("{key} does not name each of the {} layers", c.layers));
            return Err(Error::BadConfig);
        }
        for (i, t) in items.iter().enumerate() {
            let Some(s) = t.as_str() else {
                return Err(Error::BadConfig);
            };
            if is_attention {
                let Some(kind) = attention(s) else {
                    why.set(format!(
                        "layer {i} is {s}; Hy4-flash has indexed and sliding attention layers"
                    ));
                    return Err(Error::UnsupportedLayer);
                };
                c.kind[i] = kind;
            } else if s == "dense" {
                c.dense[i] = true;
            } else if s != "sparse" {
                why.set(format!(
                    "layer {i}'s MLP is {s}; Hy4-flash has dense and sparse ones"
                ));
                return Err(Error::UnsupportedLayer);
            }
        }
    }
    engram(&mut c, text, why)?;
    check_dfly(top, &c, why)?;
    let ids = resolve_eos(&parsed, &Value::Null, c.vocab)?;
    set_eos(&mut c, &ids)?;
    Ok(c)
}

fn check_dfly(top: &Map<String, Value>, c: &Config, why: &mut Why) -> Result<(), Error> {
    let kind: Vec<LayerKind> = c.kind[..c.layers]
        .iter()
        .map(|k| {
            if *k == Attention::Indexed {
                LayerKind::Indexed
            } else {
                LayerKind::Other
            }
        })
        .collect();
    let target = TargetConfig {
        hidden: u32::try_from(c.hidden).map_err(|_| Error::BadConfig)?,
        q_lora: u32::try_from(c.q_lora).map_err(|_| Error::BadConfig)?,
        kv_lora: u32::try_from(c.kv_lora).map_err(|_| Error::BadConfig)?,
        vocab: u32::try_from(c.vocab).map_err(|_| Error::BadConfig)?,
        indexed: dfly_config::Indexed {
            count: u32::try_from(c.indexed.count).map_err(|_| Error::BadConfig)?,
            nope: u32::try_from(c.indexed.nope).map_err(|_| Error::BadConfig)?,
            rope: u32::try_from(c.indexed.rope).map_err(|_| Error::BadConfig)?,
            v: u32::try_from(c.indexed.v).map_err(|_| Error::BadConfig)?,
            theta: c.indexed.theta as f32,
        },
        index_groups: u32::try_from(c.index_groups).map_err(|_| Error::BadConfig)?,
        index_ratio: u32::try_from(c.index_ratio).map_err(|_| Error::BadConfig)?,
        layers: c.layers,
        kind: &kind,
    };
    dfly_config::check(top, &target).map_err(|e| {
        why.set(e.to_string());
        Error::UnsupportedDraftConfig
    })
}

/// What this family's kernels are built for; anything else is refused before a weight is read.
///
/// Upstream: `config.zig:454  pub fn checkShapes`.
///
/// # Errors
/// `UnsupportedShapes` or `UnsupportedRope` with `why` naming the mismatch.
pub fn check_shapes(c: &Config, why: &mut Why) -> Result<(), Error> {
    for h in [c.indexed, c.sliding] {
        if h.nope != 192 || h.rope != 64 || h.v != 256 || h.count % 16 != 0 || h.count > 64 {
            why.set(format!(
                "heads {} of query/key {}+{}, value {}: this family's MLA takes 192+64, value 256, 16 to 64 heads in sixteens",
                h.count, h.nope, h.rope, h.v
            ));
            return Err(Error::UnsupportedShapes);
        }
    }
    if c.kv_lora != 512 || c.q_lora % 128 != 0 || c.hidden % 128 != 0 {
        why.set(format!(
            "kv_lora {}, q_lora {}, hidden {}: this family takes a 512-wide latent and whole 128 blocks",
            c.kv_lora, c.q_lora, c.hidden
        ));
        return Err(Error::UnsupportedShapes);
    }
    if c.latent % 128 != 0
        || c.expert_width % 128 != 0
        || c.dense_width % 128 != 0
        || c.experts > 4096
        || c.top_k == 0
        || c.top_k > 64
        || c.top_k > c.experts
    {
        why.set(format!(
            "{} experts top {}, widths {} / {} / {}: outside what the expert and routing kernels take",
            c.experts, c.top_k, c.latent, c.expert_width, c.dense_width
        ));
        return Err(Error::UnsupportedShapes);
    }
    if c.hc_mult != 4
        || c.index_dim != 128
        || c.index_ratio != 4
        || c.index_heads != 16
        || c.window < 2
        || c.engram_dim != 96
    {
        why.set(format!(
            "streams {}, indexer {} heads of {} over groups of {}, window {}, Engram rows of {}: not Hy4-flash's",
            c.hc_mult, c.index_heads, c.index_dim, c.index_ratio, c.window, c.engram_dim
        ));
        return Err(Error::UnsupportedShapes);
    }
    if c.mrope[0] + c.mrope[1] + c.mrope[2] != c.indexed.rope / 2 {
        why.set(format!(
            "mrope_section sums to {}, not half the 64 roped columns",
            c.mrope[0] + c.mrope[1] + c.mrope[2]
        ));
        return Err(Error::UnsupportedRope);
    }
    Ok(())
}

// --- core/tokenizer/eos.zig `served` policy, mirrored locally -----------------

fn eos_id(v: &Value, out: &mut Vec<u32>, vocab: usize) -> Result<(), Error> {
    let Value::Number(n) = v else {
        return Err(Error::BadEos);
    };
    let Some(id) = n.as_i64() else {
        return Err(Error::BadEos);
    };
    let Ok(id) = u32::try_from(id) else {
        return Err(Error::BadEos);
    };
    if id as usize >= vocab {
        return Err(Error::BadEos);
    }
    if !out.contains(&id) {
        out.push(id);
    }
    Ok(())
}

fn eos_add(v: &Value, out: &mut Vec<u32>, vocab: usize, in_array: bool) -> Result<(), Error> {
    match v {
        Value::Null => Ok(()),
        Value::Number(_) => eos_id(v, out, vocab),
        Value::Array(items) => {
            if in_array {
                return Err(Error::BadEos);
            }
            for item in items {
                eos_add(item, out, vocab, true)?;
            }
            Ok(())
        }
        _ => Err(Error::BadEos),
    }
}

fn eos_field(doc: &Value, out: &mut Vec<u32>, vocab: usize) -> Result<(), Error> {
    if doc.is_null() {
        return Ok(());
    }
    let Some(obj) = doc.as_object() else {
        return Err(Error::BadEos);
    };
    if let Some(v) = obj.get("eos_token_id") {
        eos_add(v, out, vocab, false)?;
    }
    Ok(())
}

fn valid_vocab(vocab: usize) -> Result<(), Error> {
    if vocab == 0 || vocab - 1 > u32::MAX as usize {
        return Err(Error::BadEos);
    }
    Ok(())
}

fn resolve_eos(model: &Value, generation: &Value, tokenizer_vocab: usize) -> Result<Vec<u32>, Error> {
    valid_vocab(tokenizer_vocab)?;
    let bound = if let Some(obj) = model.as_object() {
        let text = match obj.get("text_config") {
            Some(v) if v.is_object() => v,
            _ => model,
        };
        let value = text
            .as_object()
            .and_then(|t| t.get("vocab_size"))
            .or_else(|| obj.get("vocab_size"));
        match value {
            Some(v) => {
                let Some(n) = v.as_i64() else {
                    return Err(Error::BadEos);
                };
                let Ok(declared) = usize::try_from(n) else {
                    return Err(Error::BadEos);
                };
                valid_vocab(declared)?;
                tokenizer_vocab.min(declared)
            }
            None => tokenizer_vocab,
        }
    } else {
        tokenizer_vocab
    };
    let mut out = Vec::new();
    eos_field(model, &mut out, bound)?;
    if out.is_empty() {
        if let Some(text) = model.as_object().and_then(|m| m.get("text_config")) {
            eos_field(text, &mut out, bound)?;
        }
    }
    eos_field(generation, &mut out, bound)?;
    Ok(out)
}

fn merge_eos(initial: &[u32], generation: &Value, vocab: usize) -> Result<Vec<u32>, Error> {
    valid_vocab(vocab)?;
    let mut out = Vec::new();
    for &id in initial {
        if id as usize >= vocab {
            return Err(Error::BadEos);
        }
        if !out.contains(&id) {
            out.push(id);
        }
    }
    eos_field(generation, &mut out, vocab)?;
    Ok(out)
}

/// Debug helper: the release fixture's parsed config as a map of headline facts.
/// (Not used by tests; kept private to show no external state is kept.)
#[allow(dead_code)]
fn _field_names(text: &Map<String, Value>) -> BTreeMap<String, bool> {
    text.keys().map(|k| (k.clone(), true)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/fp8_config.json");

    fn fixture_str() -> &'static str {
        std::str::from_utf8(FIXTURE).expect("utf8 fixture")
    }

    /// Upstream: `config.zig:480  test "parse accepts both engram_fp8_embedding true and false"`.
    #[test]
    fn parse_accepts_both_engram_fp8_embedding_true_and_false() {
        let raw = fixture_str();
        let mut why = Why::default();
        let c_true = parse(raw, &mut why).expect("true parses");
        assert!(c_true.engram_fp8_embedding);
        let needle = "\"engram_fp8_embedding\": true";
        let repl = "\"engram_fp8_embedding\": false";
        let idx = raw.find(needle).expect("fixture needle");
        let alt = format!("{}{}{}", &raw[..idx], repl, &raw[idx + needle.len()..]);
        let c_false = parse(&alt, &mut why).expect("false parses");
        assert!(!c_false.engram_fp8_embedding);
    }

    /// Upstream: `config.zig:495  test "DFly2 metadata cannot silently select another CUDA draft graph"`.
    #[test]
    fn dfly2_metadata_cannot_silently_select_another_cuda_draft_graph() {
        let raw = fixture_str();
        let changes: [(&str, &str); 6] = [
            ("\"dfly_mask_token_id\": 120009", "\"dfly_mask_token_id\": 120010"),
            ("\"dfly_num_hidden_layers\": 5", "\"dfly_num_hidden_layers\": 4"),
            ("\"dfly_mtp_fusion\": \"slot0\"", "\"dfly_mtp_fusion\": \"mean\""),
            (
                "\"dfly_enable_hidden_correction\": true",
                "\"dfly_enable_hidden_correction\": false",
            ),
            (
                "\"dfly_target_index_topk\": 2048",
                "\"dfly_target_index_topk\": 1024",
            ),
            (
                "\"dfly_context_local_window\": null",
                "\"dfly_context_local_window\": 512",
            ),
        ];
        for (from, to) in changes {
            assert!(raw.contains(from), "fixture must contain {from}");
            let changed = raw.replace(from, to);
            let mut why = Why::default();
            assert_eq!(
                parse(&changed, &mut why),
                Err(Error::UnsupportedDraftConfig),
                "{from}"
            );
            assert!(why.text().contains("dfly_"), "{}", why.text());
        }
    }

    /// Upstream: `config.zig:515  test "DFly2 metadata checks both target source maps and malformed draft counts"`.
    #[test]
    fn dfly2_metadata_checks_both_target_source_maps_and_malformed_draft_counts() {
        let raw = fixture_str();
        for key in ["dfly_target_kv_layers", "dfly_target_index_layer"] {
            let mut doc: Value = serde_json::from_str(raw).expect("fixture json");
            doc.as_object_mut()
                .expect("object")
                .get_mut(key)
                .expect(key)
                .as_array_mut()
                .expect("array")[0] = Value::from(26);
            let changed = serde_json::to_string(&doc).expect("serialize");
            let mut why = Why::default();
            assert_eq!(
                parse(&changed, &mut why),
                Err(Error::UnsupportedDraftConfig),
                "{key}"
            );
            assert!(why.text().contains(key), "{}", why.text());
        }
        let changed = raw.replace(
            "\"dfly_num_hidden_layers\": 5",
            "\"dfly_num_hidden_layers\": -1",
        );
        let mut why = Why::default();
        assert_eq!(parse(&changed, &mut why), Err(Error::UnsupportedDraftConfig));
    }

    /// Upstream: `config.zig:537  test "an NVFP4 build parses without quantization_config; the FP8 release still needs its block-FP8 one"`.
    #[test]
    fn nvfp4_build_parses_without_quantization_config_and_fp8_needs_block_fp8() {
        let raw = fixture_str();
        let mut why = Why::default();
        let needle = "\"quantization_config\"";
        let idx = raw.find(needle).expect("fixture needle");
        let bare = format!(
            "{}{}{}",
            &raw[..idx],
            "\"quantization_config_absent\"",
            &raw[idx + needle.len()..]
        );
        parse_as(&bare, true, &mut why).expect("NVFP4 build parses");
        assert_eq!(
            parse(&bare, &mut why),
            Err(Error::UnsupportedQuantization)
        );
        assert_eq!(
            parse_as(raw, true, &mut why),
            Err(Error::UnsupportedQuantization)
        );
    }

    /// Port-added: full release metadata and shape checks, plus the refusal
    /// paths the upstream file exercised only through other modules.
    #[test]
    fn port_added_release_metadata_and_shape_refusals() {
        let mut why = Why::default();
        let c = parse(fixture_str(), &mut why).expect("release parses");
        check_shapes(&c, &mut why).expect("release shapes");
        assert_eq!(c.layers, 42);
        assert_eq!(c.hidden, 3072);
        assert_eq!(c.vocab, 120_832);
        assert_eq!(c.experts, 512);
        assert_eq!(c.top_k, 16);
        assert_eq!(c.latent, 1536);
        assert_eq!(c.shared_width, 1536);
        assert_eq!(c.dense_width, 13_824);
        assert_eq!(c.hc_mult, 4);
        assert_eq!(c.index_dim, 128);
        assert_eq!(c.index_ratio, 4);
        assert_eq!(c.index_heads, 16);
        assert_eq!(c.window, 512);
        assert_eq!(c.engram_dim, 96);
        assert_eq!(c.mrope, [12, 10, 10]);
        assert_eq!(c.engram_ids, [2, 12, 22, 32]);
        assert_eq!(c.engram_seed, 0);
        assert_eq!(c.engram_map, 120_818);
        assert_eq!(c.recall(), 2048);
        assert!(c.vision);
        assert_eq!(c.dfly_layers, 5);
        assert_eq!(c.image_start_token, 120_118);
        assert_eq!(c.video_token, 120_124);
        assert_eq!(c.eos[..c.eos_count], [120_025]);
        assert!(c.is_eos(120_025));
        assert!(!c.is_eos(1));
        assert!(c.is_engram_masked(c.engram_pad));
        assert_eq!(c.engram_slot(1), Some(0));
        assert_eq!(c.engram_slot(11), Some(1));
        assert_eq!(c.engram_slot(0), None);
        assert_eq!(c.kind[0], Attention::Indexed);
        assert_eq!(c.kind[2], Attention::Sliding);
        assert!(c.dense[0]);
        assert!(!c.dense[1]);
        assert!((c.indexed.theta - 10_000_000.0).abs() < 1e-6);
        assert_eq!(c.heads(0).count, 32);
        assert_eq!(c.heads(2).count, 64);

        let mut bad = c.clone();
        bad.experts = 5000;
        assert_eq!(check_shapes(&bad, &mut why), Err(Error::UnsupportedShapes));
        let mut bad = c.clone();
        bad.mrope = [12, 10, 9];
        assert_eq!(check_shapes(&bad, &mut why), Err(Error::UnsupportedRope));

        let raw = fixture_str();
        let not_family = raw.replace("\"model_type\": \"hy_v4_flash\"", "\"model_type\": \"other\"");
        assert_eq!(parse(&not_family, &mut why), Err(Error::NotHy4Flash));
        let bad_layer = raw.replacen("\"deepseek_sparse_attention\"", "\"full_attention\"", 1);
        assert_eq!(parse(&bad_layer, &mut why), Err(Error::UnsupportedLayer));
        let bad_group = raw.replace("\"n_group\": 1", "\"n_group\": 2");
        if bad_group != raw {
            assert_eq!(parse(&bad_group, &mut why), Err(Error::UnsupportedRouting));
        }
        let bad_act = raw.replacen("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", 1);
        if bad_act != raw {
            assert_eq!(parse(&bad_act, &mut why), Err(Error::UnsupportedLayout));
        }
    }

    /// Port-added: `add_eos` merges generation_config ids after config's own,
    /// validates against the vocabulary, and rejects a non-object document.
    #[test]
    fn port_added_eos_merge_and_validation() {
        let mut why = Why::default();
        let mut c = parse(fixture_str(), &mut why).expect("release parses");
        c.add_eos("{\"eos_token_id\":[120025,null,120001]}").expect("merge");
        assert_eq!(c.eos[..c.eos_count], [120_025, 120_001]);
        assert!(c.is_eos(120_001));
        assert_eq!(c.add_eos("[]"), Err(Error::BadEos));
        assert_eq!(c.add_eos("{\"eos_token_id\":120832}"), Err(Error::BadEos));
        assert_eq!(c.add_eos("{\"eos_token_id\":-1}"), Err(Error::BadEos));
        assert_eq!(
            c.add_eos("{\"eos_token_id\":[1,2,3,4,5]}"),
            Err(Error::TooManyEos)
        );
    }
}
