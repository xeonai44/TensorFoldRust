//! GLM-5.3's shape (model_type glm_moe_dsa) from an MLX pack's config.json:
//! one Mac, one stored width.
//!
//! Port of `zig/src/families/glm_ax/config.zig` (195 lines).

use serde_json::{Map, Value};

pub const MAX_LAYERS: usize = 96;
/// The longest context the family admits.
pub const MAX_CONTEXT: u32 = 1_048_576;
/// The one stored width the family reads.
pub const BITS: u32 = 4;
pub const GROUP: u32 = 64;
/// The format name a glm_moe_dsa folder of this family is dispatched and advertised by.
pub const FORMAT: &str = "mlx-q4g64";
/// The file that marks an EXLR8 pack: glm_dsa keeps opening those.
pub const EXLR8_MANIFEST: &str = "manifests/exlr8-manifest-home.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotGlmMoeDsa,
    BadConfig,
    UnsupportedRope,
    UnsupportedGlmShape,
    NotMlxAffine,
    UnsupportedGlmQuantization,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::NotGlmMoeDsa => "NotGlmMoeDsa",
            Error::BadConfig => "BadConfig",
            Error::UnsupportedRope => "UnsupportedRope",
            Error::UnsupportedGlmShape => "UnsupportedGlmShape",
            Error::NotMlxAffine => "NotMlxAffine",
            Error::UnsupportedGlmQuantization => "UnsupportedGlmQuantization",
            Error::Io => "Io",
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub eps: f32,
    pub dense_layers: u32,
    pub dense_inter: u32,
    pub experts: u32,
    pub topk: u32,
    pub moe_inter: u32,
    pub routed_scale: f32,
    pub heads: u32,
    pub nope: u32,
    pub rope: u32,
    pub v_dim: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    pub rope_theta: f64,
    pub i_heads: u32,
    pub i_dim: u32,
    pub i_topk: u32,
    pub mtp: u32,
    pub eos: [u32; 3],
    pub eos_n: u32,
    /// Layer i runs its own indexer when set; otherwise it reuses the last full layer's top-k.
    pub full: [bool; MAX_LAYERS],
}

impl Config {
    /// Upstream: `config.zig  pub fn isMoe`.
    #[must_use]
    pub fn is_moe(&self, i: u32) -> bool {
        i >= self.dense_layers
    }

    /// Upstream: `config.zig  pub fn qHead`.
    #[must_use]
    pub fn q_head(&self) -> u32 {
        self.nope + self.rope
    }

    /// The full layer whose top-k layer i uses.
    ///
    /// Upstream: `config.zig  pub fn indexFrom`.
    #[must_use]
    pub fn index_from(&self, i: u32) -> u32 {
        let mut l = i;
        while l > 0 && !self.full[l as usize] {
            l -= 1;
        }
        l
    }

    #[must_use]
    pub fn full_count(&self) -> usize {
        self.full.iter().filter(|&&b| b).count()
    }
}

fn int(o: &Map<String, Value>, key: &str) -> Result<u32, Error> {
    let v = o.get(key).ok_or(Error::BadConfig)?;
    let Some(n) = v.as_i64() else {
        return Err(Error::BadConfig);
    };
    u32::try_from(n).map_err(|_| Error::BadConfig)
}

fn float(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    match o.get(key).ok_or(Error::BadConfig)? {
        Value::Number(n) => n.as_f64().ok_or(Error::BadConfig),
        _ => Err(Error::BadConfig),
    }
}

fn text<'a>(o: &'a Map<String, Value>, key: &str, default: &'a str) -> &'a str {
    match o.get(key) {
        None => default,
        Some(Value::String(s)) => s,
        Some(_) => "",
    }
}

fn one(o: &Map<String, Value>, key: &str) -> bool {
    match o.get(key) {
        None => true,
        Some(Value::Number(n)) => n.as_i64() == Some(1),
        Some(_) => false,
    }
}

fn same_width(o: &Map<String, Value>) -> Result<(), Error> {
    if let Some(m) = o.get("mode") {
        if m.as_str() != Some("affine") {
            return Err(Error::NotMlxAffine);
        }
    }
    let b = o.get("bits").ok_or(Error::UnsupportedGlmQuantization)?;
    let g = o
        .get("group_size")
        .ok_or(Error::UnsupportedGlmQuantization)?;
    if b.as_i64() != Some(i64::from(BITS)) || g.as_i64() != Some(i64::from(GROUP)) {
        return Err(Error::UnsupportedGlmQuantization);
    }
    Ok(())
}

fn width(t: &Map<String, Value>) -> Result<(), Error> {
    let Some(q) = t.get("quantization") else {
        return Err(Error::NotMlxAffine);
    };
    let Some(qo) = q.as_object() else {
        return Err(Error::NotMlxAffine);
    };
    same_width(qo)?;
    for v in qo.values() {
        if let Some(obj) = v.as_object() {
            same_width(obj)?;
        }
    }
    Ok(())
}

fn shape(t: &Map<String, Value>) -> Result<Config, Error> {
    if text(t, "model_type", "") != "glm_moe_dsa" {
        return Err(Error::NotGlmMoeDsa);
    }
    let mut c = Config {
        hidden: int(t, "hidden_size")?,
        layers: int(t, "num_hidden_layers")?,
        vocab: int(t, "vocab_size")?,
        eps: float(t, "rms_norm_eps")? as f32,
        dense_layers: int(t, "first_k_dense_replace")?,
        dense_inter: int(t, "intermediate_size")?,
        experts: int(t, "n_routed_experts")?,
        topk: int(t, "num_experts_per_tok")?,
        moe_inter: int(t, "moe_intermediate_size")?,
        routed_scale: float(t, "routed_scaling_factor")? as f32,
        heads: int(t, "num_attention_heads")?,
        nope: int(t, "qk_nope_head_dim")?,
        rope: int(t, "qk_rope_head_dim")?,
        v_dim: int(t, "v_head_dim")?,
        q_lora: int(t, "q_lora_rank")?,
        kv_lora: int(t, "kv_lora_rank")?,
        rope_theta: 0.0,
        i_heads: int(t, "index_n_heads")?,
        i_dim: int(t, "index_head_dim")?,
        i_topk: int(t, "index_topk")?,
        mtp: 0,
        eos: [154820, 154827, 154829],
        eos_n: 3,
        full: [false; MAX_LAYERS],
    };
    let rp = t.get("rope_parameters").ok_or(Error::BadConfig)?;
    let Some(rpo) = rp.as_object() else {
        return Err(Error::UnsupportedRope);
    };
    if text(rpo, "rope_type", "") != "default" {
        return Err(Error::UnsupportedRope);
    }
    c.rope_theta = float(rpo, "rope_theta")?;
    let kinds = t.get("indexer_types").ok_or(Error::BadConfig)?;
    let Some(items) = kinds.as_array() else {
        return Err(Error::BadConfig);
    };
    if items.len() != c.layers as usize || c.layers == 0 || c.layers as usize >= MAX_LAYERS {
        return Err(Error::BadConfig);
    }
    for (i, v) in items.iter().enumerate() {
        let Some(s) = v.as_str() else {
            return Err(Error::BadConfig);
        };
        if s == "full" {
            c.full[i] = true;
        } else if s != "shared" {
            return Err(Error::BadConfig);
        }
    }
    if !c.full[0] || c.dense_layers > c.layers || c.topk == 0 || c.topk > c.experts {
        return Err(Error::BadConfig);
    }
    if let Some(v) = t.get("eos_token_id") {
        let Some(items) = v.as_array() else {
            return Err(Error::BadConfig);
        };
        if items.len() > c.eos.len() {
            return Err(Error::BadConfig);
        }
        c.eos_n = items.len() as u32;
        for (i, e) in items.iter().enumerate() {
            let Some(n) = e.as_i64() else {
                return Err(Error::BadConfig);
            };
            c.eos[i] = u32::try_from(n).map_err(|_| Error::BadConfig)?;
        }
    }
    let plain = one(t, "n_group") && one(t, "topk_group") && one(t, "n_shared_experts");
    let sigmoid = text(t, "scoring_func", "sigmoid") == "sigmoid";
    let shaped = c.hidden == 6144
        && c.kv_lora == 512
        && c.rope == 64
        && c.nope == 192
        && c.v_dim == 256
        && c.q_lora == 2048
        && c.i_heads == 32
        && c.i_dim == 128
        && c.i_topk == 2048
        && c.moe_inter == 2048;
    let packs = c.heads > 0
        && c.vocab > 0
        && c.experts > 0
        && c.dense_inter > 0
        && c.dense_inter % GROUP == 0;
    if !plain || !sigmoid || !shaped || !packs {
        return Err(Error::UnsupportedGlmShape);
    }
    Ok(c)
}

/// config.json of an MLX glm_moe_dsa pack.
///
/// Upstream: `config.zig  pub fn parse`.
pub fn parse(json: &str) -> Result<Config, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::BadConfig)?;
    let Some(t) = doc.as_object() else {
        return Err(Error::BadConfig);
    };
    let c = shape(t)?;
    width(t)?;
    Ok(c)
}

/// Upstream: `config.zig  pub fn read`.
pub fn read(dir: &std::path::Path) -> Result<Config, Error> {
    let bytes = std::fs::read_to_string(dir.join("config.json")).map_err(|_| Error::Io)?;
    parse(&bytes)
}

/// `c` with the MTP head beside the pack, or without one.
///
/// Upstream: `config.zig  pub fn headed`.
pub fn headed(mut c: Config, on: bool) -> Result<Config, Error> {
    if c.layers as usize + 1 > MAX_LAYERS {
        return Err(Error::BadConfig);
    }
    c.mtp = u32::from(on);
    c.full[c.layers as usize] = on;
    Ok(c)
}

/// Whether config.json carries MLX's `quantization` block.
///
/// Upstream: `config.zig  pub fn isMlx`.
#[must_use]
pub fn is_mlx(json: &str) -> bool {
    serde_json::from_str::<Value>(json)
        .ok()
        .and_then(|v| v.as_object().and_then(|o| o.get("quantization").cloned()))
        .is_some_and(|q| q.is_object())
}

/// Whether a glm_moe_dsa folder is this family's: an MLX pack with no EXLR8 manifest.
///
/// Upstream: `config.zig  pub fn opens`.
#[must_use]
pub fn opens(dir: &std::path::Path) -> bool {
    if dir.join(EXLR8_MANIFEST).exists() {
        return false;
    }
    let Ok(bytes) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    is_mlx(&bytes)
}
