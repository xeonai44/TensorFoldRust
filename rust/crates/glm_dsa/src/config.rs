//! GLM-5.3's shape (`model_type glm_moe_dsa`) from config.json, and one Mac's
//! share of it under tensor parallelism.
//!
//! Port of `zig/src/families/glm_dsa/config.zig` (161 lines).

use serde_json::{Map, Value};

pub const MAX_LAYERS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadConfig,
    NotGlmMoeDsa,
    UnsupportedRope,
    UnsupportedGlmShape,
    BadSplit,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConfigError::BadConfig => "BadConfig",
            ConfigError::NotGlmMoeDsa => "NotGlmMoeDsa",
            ConfigError::UnsupportedRope => "UnsupportedRope",
            ConfigError::UnsupportedGlmShape => "UnsupportedGlmShape",
            ConfigError::BadSplit => "BadSplit",
        })
    }
}

impl std::error::Error for ConfigError {}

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
    /// This Mac's rank of `ranks`: its attention heads, dense rows, expert halves and vocabulary rows.
    pub rank: u32,
    pub ranks: u32,
}

impl Default for Config {
    fn default() -> Config {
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
    /// Upstream: `config.zig:37  isMoe`.
    #[must_use]
    pub fn is_moe(&self, i: u32) -> bool {
        i >= self.dense_layers
    }

    /// Upstream: `config.zig:40  qHead`.
    #[must_use]
    pub fn q_head(&self) -> u32 {
        self.nope + self.rope
    }

    /// The attention heads this Mac runs: `[head0, head0 + localHeads)`.
    ///
    /// Upstream: `config.zig:44  localHeads`.
    #[must_use]
    pub fn local_heads(&self) -> u32 {
        self.heads / self.ranks
    }

    /// Upstream: `config.zig:47  head0`.
    #[must_use]
    pub fn head0(&self) -> u32 {
        self.rank * self.local_heads()
    }

    /// Each routed or shared expert's 128-channel halves this Mac holds:
    /// `[half0, half0 + localHalves)`.
    ///
    /// Upstream: `config.zig:51  localHalves`.
    #[must_use]
    pub fn local_halves(&self) -> u32 {
        self.moe_inter / 128 / self.ranks
    }

    /// Upstream: `config.zig:54  half0`.
    #[must_use]
    pub fn half0(&self) -> u32 {
        self.rank * self.local_halves()
    }

    /// Upstream: `config.zig:57  localDense`.
    #[must_use]
    pub fn local_dense(&self) -> u32 {
        self.dense_inter / self.ranks
    }

    /// The head's vocabulary rows `[lo, hi)` this Mac computes.
    ///
    /// Upstream: `config.zig:60  vocabPart`.
    #[must_use]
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

    /// The full layer whose top-k layer i uses: itself when it has an indexer.
    ///
    /// Upstream: `config.zig:67  indexFrom`.
    #[must_use]
    pub fn index_from(&self, i: u32) -> u32 {
        let mut l = i;
        while l > 0 && !self.full[l as usize] {
            l -= 1;
        }
        l
    }
}

fn int(o: &Map<String, Value>, key: &str) -> Result<i64, ConfigError> {
    match o.get(key) {
        Some(Value::Number(n)) if n.as_i64().is_some() => Ok(n.as_i64().unwrap_or(0)),
        _ => Err(ConfigError::BadConfig),
    }
}

fn float(o: &Map<String, Value>, key: &str) -> Result<f64, ConfigError> {
    match o.get(key) {
        Some(Value::Number(n)) => n.as_f64().ok_or(ConfigError::BadConfig),
        _ => Err(ConfigError::BadConfig),
    }
}

fn str_of<'a>(o: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    o.get(key).and_then(Value::as_str)
}

fn uint(v: i64) -> Result<u32, ConfigError> {
    u32::try_from(v).map_err(|_| ConfigError::BadConfig)
}

/// config.json of a glm_moe_dsa checkpoint; a shape the kernels do not take is
/// refused.
///
/// Upstream: `config.zig:98  pub fn parse`.
///
/// # Errors
/// [`ConfigError`] naming the refusal.
pub fn parse(json: &str) -> Result<Config, ConfigError> {
    let parsed: Value = serde_json::from_str(json).map_err(|_| ConfigError::BadConfig)?;
    let t = parsed.as_object().ok_or(ConfigError::BadConfig)?;
    if str_of(t, "model_type").unwrap_or("") != "glm_moe_dsa" {
        return Err(ConfigError::NotGlmMoeDsa);
    }
    let mut c = Config {
        hidden: uint(int(t, "hidden_size")?)?,
        layers: uint(int(t, "num_hidden_layers")?)?,
        vocab: uint(int(t, "vocab_size")?)?,
        eps: float(t, "rms_norm_eps")? as f32,
        dense_layers: uint(int(t, "first_k_dense_replace")?)?,
        dense_inter: uint(int(t, "intermediate_size")?)?,
        experts: uint(int(t, "n_routed_experts")?)?,
        topk: uint(int(t, "num_experts_per_tok")?)?,
        moe_inter: uint(int(t, "moe_intermediate_size")?)?,
        routed_scale: float(t, "routed_scaling_factor")? as f32,
        heads: uint(int(t, "num_attention_heads")?)?,
        nope: uint(int(t, "qk_nope_head_dim")?)?,
        rope: uint(int(t, "qk_rope_head_dim")?)?,
        v_dim: uint(int(t, "v_head_dim")?)?,
        q_lora: uint(int(t, "q_lora_rank")?)?,
        kv_lora: uint(int(t, "kv_lora_rank")?)?,
        i_heads: uint(int(t, "index_n_heads")?)?,
        i_dim: uint(int(t, "index_head_dim")?)?,
        i_topk: uint(int(t, "index_topk")?)?,
        mtp: uint(int(t, "num_nextn_predict_layers")?)?,
        ..Config::default()
    };
    let rp = t
        .get("rope_parameters")
        .and_then(Value::as_object)
        .ok_or(ConfigError::BadConfig)?;
    if str_of(rp, "rope_type").unwrap_or("") != "default" {
        return Err(ConfigError::UnsupportedRope);
    }
    c.rope_theta = float(rp, "rope_theta")?;
    let types = t
        .get("indexer_types")
        .and_then(Value::as_array)
        .ok_or(ConfigError::BadConfig)?;
    if types.len() != c.layers as usize || c.layers + c.mtp > MAX_LAYERS as u32 {
        return Err(ConfigError::BadConfig);
    }
    for (i, v) in types.iter().enumerate() {
        match v.as_str() {
            Some("full") => c.full[i] = true,
            Some("shared") => {}
            _ => return Err(ConfigError::BadConfig),
        }
    }
    if !c.full[0] {
        return Err(ConfigError::BadConfig);
    }
    // the MTP layer runs its own indexer (its weights carry one)
    if c.mtp > 0 {
        c.full[c.layers as usize] = true;
    }
    if let Some(Value::Array(items)) = t.get("eos_token_id") {
        if items.len() <= 3 {
            c.eos_n = items.len() as u32;
            for (i, e) in items.iter().enumerate() {
                c.eos[i] = uint(e.as_i64().ok_or(ConfigError::BadConfig)?)?;
            }
        }
    }
    let plain = match t.get("n_group") {
        Some(v) => int_val(v) == Some(1),
        None => true,
    } && match t.get("topk_group") {
        Some(v) => int_val(v) == Some(1),
        None => true,
    };
    let sigmoid = str_of(t, "scoring_func").unwrap_or("sigmoid") == "sigmoid";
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
        return Err(ConfigError::UnsupportedGlmShape);
    }
    Ok(c)
}

fn int_val(v: &Value) -> Option<i64> {
    v.as_i64()
}

/// Tensor parallel over `ranks` Macs: heads, dense rows, expert halves and
/// vocabulary rows split evenly.
///
/// Upstream: `config.zig:137  pub fn split`.
///
/// # Errors
/// [`ConfigError::BadSplit`] when a dimension does not split evenly.
pub fn split(c: &mut Config, rank: u32, ranks: u32) -> Result<(), ConfigError> {
    if ranks == 0
        || rank >= ranks
        || c.heads % ranks != 0
        || (c.moe_inter / 128) % ranks != 0
        || c.dense_inter % (128 * ranks) != 0
    {
        return Err(ConfigError::BadSplit);
    }
    c.rank = rank;
    c.ranks = ranks;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `config.zig:150  test "GLM-5.3's indexer pattern: layers 0-2 full, then every fourth from 6; shared layers reuse the last full one"`.
    #[test]
    fn glm_53s_indexer_pattern_layers_0_2_full_then_every_fourth_from_6_shared_layers_reuse_the_last_full_one()
    {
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
        assert_eq!(split(&mut c, 0, 3), Err(ConfigError::BadSplit));
    }

    /// Port-added: a minimal GLM-5.3 config parses with the release's geometry and indexer kinds.
    #[test]
    fn port_added_parse_admits_the_release_geometry_and_refuses_bad_shapes() {
        let json = r#"{"model_type":"glm_moe_dsa","hidden_size":6144,"num_hidden_layers":78,"vocab_size":154880,"rms_norm_eps":1e-05,"first_k_dense_replace":3,"intermediate_size":12288,"n_routed_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":2048,"routed_scaling_factor":2.5,"num_attention_heads":64,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"v_head_dim":256,"q_lora_rank":2048,"kv_lora_rank":512,"index_n_heads":32,"index_head_dim":128,"index_topk":2048,"num_nextn_predict_layers":1,"rope_parameters":{"rope_type":"default","rope_theta":8000000.0},"n_group":1,"topk_group":1,"scoring_func":"sigmoid","eos_token_id":[154820,154827,154829],"indexer_types":["full","full","full","shared","shared","shared","full","shared","shared","shared","full","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared","shared"]}"#;
        let c = parse(json).unwrap();
        assert_eq!(c.layers, 78);
        assert_eq!(c.mtp, 1);
        assert!(c.full[0] && c.full[6] && !c.full[5] && c.full[78]);
        assert_eq!(c.q_head(), 256);
        assert!(c.is_moe(3) && !c.is_moe(2));
        assert_eq!(c.eos_n, 3);
        assert_eq!(parse(&json.replace("glm_moe_dsa", "qwen3")), Err(ConfigError::NotGlmMoeDsa));
        assert_eq!(
            parse(&json.replace("\"rope_type\":\"default\"", "\"rope_type\":\"yarn\"")),
            Err(ConfigError::UnsupportedRope)
        );
    }
}
