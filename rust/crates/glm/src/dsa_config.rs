//! GLM-5.3's shape (model_type glm_moe_dsa) from config.json, and one Mac's
//! share of it under tensor parallelism.
//!
//! Port of `zig/src/families/glm_dsa/config.zig` (161 lines).

use serde_json::{Map, Value};

/// The most layers a config may name (config.zig:5).
pub const MAX_LAYERS: usize = 96;

/// GLM-5.3's shape (config.zig:7 Config).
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
    /// Layer i runs its own indexer when set; otherwise it reuses the last
    /// full layer's top-k (config.zig:31).
    pub full: [bool; MAX_LAYERS],
    /// This Mac's rank of `ranks`: its attention heads, dense rows, expert
    /// halves and vocabulary rows (config.zig:33-34).
    pub rank: u32,
    pub ranks: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            hidden: 6144,
            layers: 78,
            vocab: 154880,
            eps: 1e-5,
            dense_layers: 3,
            dense_inter: 12288,
            experts: 256,
            topk: 8,
            moe_inter: 2048,
            routed_scale: 2.5,
            heads: 64,
            nope: 192,
            rope: 64,
            v_dim: 256,
            q_lora: 2048,
            kv_lora: 512,
            rope_theta: 8e6,
            i_heads: 32,
            i_dim: 128,
            i_topk: 2048,
            mtp: 1,
            eos: [154820, 154827, 154829],
            eos_n: 3,
            full: [false; MAX_LAYERS],
            rank: 0,
            ranks: 1,
        }
    }
}

impl Config {
    pub fn is_moe(&self, i: u32) -> bool {
        i >= self.dense_layers
    }
    pub fn q_head(&self) -> u32 {
        self.nope + self.rope
    }
    /// The attention heads this Mac runs: `[head0, head0 + localHeads)`.
    pub fn local_heads(&self) -> u32 {
        self.heads / self.ranks
    }
    pub fn head0(&self) -> u32 {
        self.rank * self.local_heads()
    }
    /// Each routed or shared expert's 128-channel halves this Mac holds.
    pub fn local_halves(&self) -> u32 {
        self.moe_inter / 128 / self.ranks
    }
    pub fn half0(&self) -> u32 {
        self.rank * self.local_halves()
    }
    pub fn local_dense(&self) -> u32 {
        self.dense_inter / self.ranks
    }
    /// The head's vocabulary rows `[lo, hi)` this Mac computes.
    pub fn vocab_part(&self) -> [u32; 2] {
        let n = self.vocab / self.ranks;
        [
            self.rank * n,
            if self.rank + 1 == self.ranks {
                self.vocab
            } else {
                (self.rank + 1) * n
            },
        ]
    }
    /// The full layer whose top-k layer i uses: itself when it has an
    /// indexer (config.zig:65).
    pub fn index_from(&self, i: u32) -> u32 {
        let mut l = i;
        while l > 0 && !self.full[l as usize] {
            l -= 1;
        }
        l
    }
}

/// The config's refusals (config.zig's own set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotGlmMoeDsa,
    UnsupportedRope,
    UnsupportedGlmShape,
    BadSplit,
    Json,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotGlmMoeDsa => "NotGlmMoeDsa",
            Error::UnsupportedRope => "UnsupportedRope",
            Error::UnsupportedGlmShape => "UnsupportedGlmShape",
            Error::BadSplit => "BadSplit",
            Error::Json => "Json",
        })
    }
}

impl std::error::Error for Error {}

fn int(o: &Map<String, Value>, key: &str) -> Result<i64, Error> {
    o.get(key).and_then(Value::as_i64).ok_or(Error::BadConfig)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    o.get(key).and_then(Value::as_f64).ok_or(Error::BadConfig)
}

fn string<'a>(o: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    o.get(key).and_then(Value::as_str)
}

/// config.json of a glm_moe_dsa checkpoint; a shape the kernels do not take
/// is refused (config.zig:92 parse).
///
/// # Errors
/// The JSON's parse, a missing or mistyped field, an unsupported rope, or a
/// shape the kernels do not take.
pub fn parse(json: &str) -> Result<Config, Error> {
    let value: Value = serde_json::from_str(json).map_err(|_| Error::Json)?;
    let t = value.as_object().ok_or(Error::Json)?;
    if string(t, "model_type").unwrap_or("") != "glm_moe_dsa" {
        return Err(Error::NotGlmMoeDsa);
    }
    let mut c = Config {
        hidden: int(t, "hidden_size")? as u32,
        layers: int(t, "num_hidden_layers")? as u32,
        vocab: int(t, "vocab_size")? as u32,
        eps: number(t, "rms_norm_eps")? as f32,
        dense_layers: int(t, "first_k_dense_replace")? as u32,
        dense_inter: int(t, "intermediate_size")? as u32,
        experts: int(t, "n_routed_experts")? as u32,
        topk: int(t, "num_experts_per_tok")? as u32,
        moe_inter: int(t, "moe_intermediate_size")? as u32,
        routed_scale: number(t, "routed_scaling_factor")? as f32,
        heads: int(t, "num_attention_heads")? as u32,
        nope: int(t, "qk_nope_head_dim")? as u32,
        rope: int(t, "qk_rope_head_dim")? as u32,
        v_dim: int(t, "v_head_dim")? as u32,
        q_lora: int(t, "q_lora_rank")? as u32,
        kv_lora: int(t, "kv_lora_rank")? as u32,
        i_heads: int(t, "index_n_heads")? as u32,
        i_dim: int(t, "index_head_dim")? as u32,
        i_topk: int(t, "index_topk")? as u32,
        mtp: int(t, "num_nextn_predict_layers")? as u32,
        ..Config::default()
    };
    let rp = t.get("rope_parameters").ok_or(Error::BadConfig)?;
    let rp = rp.as_object().ok_or(Error::UnsupportedRope)?;
    if string(rp, "rope_type").unwrap_or("") != "default" {
        return Err(Error::UnsupportedRope);
    }
    c.rope_theta = number(rp, "rope_theta")?;
    let Some(types) = t.get("indexer_types").and_then(Value::as_array) else {
        return Err(Error::BadConfig);
    };
    if types.len() != c.layers as usize || c.layers + c.mtp > MAX_LAYERS as u32 {
        return Err(Error::BadConfig);
    }
    for (i, v) in types.iter().enumerate() {
        let Some(v) = v.as_str() else {
            return Err(Error::BadConfig);
        };
        if v == "full" {
            c.full[i] = true;
        } else if v != "shared" {
            return Err(Error::BadConfig);
        }
    }
    if !c.full[0] {
        return Err(Error::BadConfig);
    }
    // the MTP layer runs its own indexer (its weights carry one)
    if c.mtp > 0 {
        c.full[c.layers as usize] = true;
    }
    if let Some(v) = t.get("eos_token_id").and_then(Value::as_array)
        && v.len() <= 3
    {
        c.eos_n = v.len() as u32;
        for (i, e) in v.iter().enumerate() {
            c.eos[i] = e.as_i64().ok_or(Error::BadConfig)? as u32;
        }
    }
    let plain = t.get("n_group").and_then(Value::as_i64).unwrap_or(1) == 1
        && t.get("topk_group").and_then(Value::as_i64).unwrap_or(1) == 1;
    let sigmoid = string(t, "scoring_func").unwrap_or("sigmoid") == "sigmoid";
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
    if !plain || !sigmoid || !shaped {
        return Err(Error::UnsupportedGlmShape);
    }
    Ok(c)
}

/// Tensor parallel over `ranks` Macs: heads, dense rows, expert halves and
/// vocabulary rows split evenly (config.zig:143 split).
///
/// # Errors
/// [`Error::BadSplit`] for no ranks, a rank past them, or a count that does
/// not split.
pub fn split(c: &mut Config, rank: u32, ranks: u32) -> Result<(), Error> {
    if ranks == 0
        || rank >= ranks
        || c.heads % ranks != 0
        || (c.moe_inter / 128) % ranks != 0
        || c.dense_inter % (128 * ranks) != 0
    {
        return Err(Error::BadSplit);
    }
    c.rank = rank;
    c.ranks = ranks;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (config.zig:150): the indexer pattern and one Mac's
    /// share.
    #[test]
    fn the_indexer_pattern_and_share() {
        let mut c = Config::default();
        for i in [0u32, 1, 2, 6, 10, 74] {
            c.full[i as usize] = true;
        }
        assert_eq!(c.index_from(5), 2);
        assert_eq!(c.index_from(9), 6);
        assert_eq!(c.index_from(77), 74);
        split(&mut c, 1, 2).unwrap();
        assert_eq!(c.head0(), 32);
        assert_eq!(c.half0(), 8);
        assert_eq!(c.vocab_part(), [77440, 154880]);
        assert_eq!(split(&mut c, 0, 3), Err(Error::BadSplit));
    }

    /// A supported config parses to its declared shape; a foreign model type
    /// refuses.
    #[test]
    fn a_declared_shape_parses_and_a_foreign_one_refuses() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 6144, "num_hidden_layers": 4, "vocab_size": 154880,
            "rms_norm_eps": 1e-5, "first_k_dense_replace": 1, "intermediate_size": 12288,
            "n_routed_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 2048,
            "routed_scaling_factor": 2.5, "num_attention_heads": 64,
            "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "q_lora_rank": 2048, "kv_lora_rank": 512,
            "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "num_nextn_predict_layers": 1,
            "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
            "indexer_types": ["full", "shared", "shared", "shared"],
            "eos_token_id": [154820, 154827]
        }"#;
        let c = parse(json).unwrap();
        assert_eq!((c.hidden, c.layers, c.experts), (6144, 4, 16));
        assert!(c.full[0]);
        // the MTP layer runs its own indexer
        assert!(c.full[4]);
        assert_eq!(c.eos_n, 2);
        assert!(c.is_moe(1) && !c.is_moe(0));
        assert_eq!(c.q_head(), 256);
        // a foreign model type
        let other = json.replace("glm_moe_dsa", "glm_moe");
        assert_eq!(parse(&other).err(), Some(Error::NotGlmMoeDsa));
        // an unsupported rope
        let rope = json.replace("\"default\"", "\"neox\"");
        assert_eq!(parse(&rope).err(), Some(Error::UnsupportedRope));
        // a shape the kernels do not take
        let wide = json.replace("\"kv_lora_rank\": 512", "\"kv_lora_rank\": 256");
        assert_eq!(parse(&wide).err(), Some(Error::UnsupportedGlmShape));
    }
}
