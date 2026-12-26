//! Kimi K3's text model shape from config.json's text_config, and which
//! layers are KDA or MLA.
//!
//! Port of `zig/src/families/kimi_k3/config.zig` (133 lines) — the
//! defaults, the parse, and the kind/position arithmetic.

use std::collections::HashSet;

use crate::dsa_config::{self, Indexer};

/// Why a config refused (upstream config.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    TooManyLayers,
    Dsa(dsa_config::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadConfig => f.write_str("the config's fields are malformed"),
            Error::TooManyLayers => f.write_str("the config names more than 128 layers"),
            Error::Dsa(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<dsa_config::Error> for Error {
    fn from(e: dsa_config::Error) -> Self {
        Error::Dsa(e)
    }
}

/// A layer's mixer (upstream config.zig:4  Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Kda,
    Mla,
}

/// The text model's shape (upstream config.zig:6  Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub dsa: Option<Indexer>,
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub eps: f32,
    pub dense_layers: u32,
    pub dense_inter: u32,
    pub experts: u32,
    pub topk: u32,
    pub shared_inter: u32,
    pub moe_inter: u32,
    pub latent: u32,
    pub kda_heads: u32,
    pub kda_dim: u32,
    pub conv: u32,
    pub lower_bound: f32,
    pub mla_heads: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    pub nope: u32,
    pub rope: u32,
    pub v_dim: u32,
    pub block: u32,
    pub situ_beta: f32,
    pub situ_linear: f32,
    pub routed_scale: f32,
    /// 0-based layer i is MLA when i + 1 is in config's 1-based
    /// full_attn_layers.
    pub full_attn: HashSet<u32>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            dsa: None,
            hidden: 7168,
            layers: 93,
            vocab: 163840,
            eps: 1e-5,
            dense_layers: 1,
            dense_inter: 33792,
            experts: 896,
            topk: 16,
            shared_inter: 6144,
            moe_inter: 3072,
            latent: 3584,
            kda_heads: 96,
            kda_dim: 128,
            conv: 4,
            lower_bound: -5.0,
            mla_heads: 96,
            q_lora: 1536,
            kv_lora: 512,
            nope: 128,
            rope: 64,
            v_dim: 128,
            block: 12,
            situ_beta: 4.0,
            situ_linear: 25.0,
            routed_scale: 1.0,
            full_attn: default_full(),
        }
    }
}

/// The defaults' full-attention layers (upstream config.zig:70
/// defaultFull): layers 4, 8, ..., 92 and the last.
fn default_full() -> HashSet<u32> {
    let mut s = HashSet::new();
    let mut l: u32 = 4;
    while l <= 92 {
        s.insert(l - 1);
        l += 4;
    }
    s.insert(92);
    s
}

impl Config {
    /// K3.1's evaluation-token ceiling when this config declares DSA
    /// (upstream config.zig:32  pub fn checkEnd).
    ///
    /// # Errors
    /// [`dsa_config::Error::K31ContextLimit`] past the K3.1 prefix limit.
    pub fn check_end(&self, pos: u32, rows: u32) -> Result<(), dsa_config::Error> {
        if self.dsa.is_some() {
            dsa_config::check_end(pos, rows)
        } else {
            Ok(())
        }
    }

    pub fn kind(&self, i: u32) -> Kind {
        if self.full_attn.contains(&i) {
            Kind::Mla
        } else {
            Kind::Kda
        }
    }

    pub fn is_moe(&self, i: u32) -> bool {
        i >= self.dense_layers
    }

    pub fn kda_width(&self) -> u32 {
        self.kda_heads * self.kda_dim
    }

    pub fn q_head(&self) -> u32 {
        self.nope + self.rope
    }

    /// Attention-residual block entries a row carries into layer i's first
    /// residual (upstream config.zig:36  blocksBefore).
    pub fn blocks_before(&self, i: u32) -> u32 {
        i.div_ceil(self.block) // upstream's (i + block - 1) / block
    }

    pub fn count_kind(&self, k: Kind) -> u32 {
        (0..self.layers).filter(|&i| self.kind(i) == k).count() as u32
    }

    /// Dense index of layer i among the layers of its kind (state arenas
    /// are per kind; upstream config.zig:46  kindIndex).
    pub fn kind_index(&self, i: u32) -> u32 {
        (0..i).filter(|&j| self.kind(j) == self.kind(i)).count() as u32
    }
}

/// The text_config of a Kimi K3 config.json; unknown or vision fields are
/// ignored (upstream config.zig:78  parse).
pub fn parse(json: &[u8]) -> Result<Config, Error> {
    let root: serde_json::Value =
        serde_json::from_slice(json).map_err(|_| Error::BadConfig)?;
    let root_obj = root.as_object().ok_or(Error::BadConfig)?;
    let t = root
        .get("text_config")
        .unwrap_or(&root)
        .as_object()
        .ok_or(Error::BadConfig)?;
    let mut c = Config {
        dsa: dsa_config::parse(root_obj, t)?,
        ..Config::default()
    };
    let ints: [(&str, &str); 16] = [
        ("hidden_size", "hidden"),
        ("num_hidden_layers", "layers"),
        ("vocab_size", "vocab"),
        ("first_k_dense_replace", "dense_layers"),
        ("intermediate_size", "dense_inter"),
        ("num_experts", "experts"),
        ("num_experts_per_token", "topk"),
        ("moe_intermediate_size", "moe_inter"),
        ("routed_expert_hidden_size", "latent"),
        ("num_attention_heads", "mla_heads"),
        ("q_lora_rank", "q_lora"),
        ("kv_lora_rank", "kv_lora"),
        ("qk_nope_head_dim", "nope"),
        ("qk_rope_head_dim", "rope"),
        ("v_head_dim", "v_dim"),
        ("attn_res_block_size", "block"),
    ];
    for (from, to) in ints {
        if let Some(v) = t.get(from).and_then(|v| v.as_u64()) {
            let v = u32::try_from(v).map_err(|_| Error::BadConfig)?;
            match to {
                "hidden" => c.hidden = v,
                "layers" => c.layers = v,
                "vocab" => c.vocab = v,
                "dense_layers" => c.dense_layers = v,
                "dense_inter" => c.dense_inter = v,
                "experts" => c.experts = v,
                "topk" => c.topk = v,
                "moe_inter" => c.moe_inter = v,
                "latent" => c.latent = v,
                "mla_heads" => c.mla_heads = v,
                "q_lora" => c.q_lora = v,
                "kv_lora" => c.kv_lora = v,
                "nope" => c.nope = v,
                "rope" => c.rope = v,
                "v_dim" => c.v_dim = v,
                "block" => c.block = v,
                _ => unreachable!("the pairs name every field"),
            }
        }
    }
    let floats: [(&str, &str); 4] = [
        ("rms_norm_eps", "eps"),
        ("activation_situ_beta", "situ_beta"),
        ("activation_situ_linear_beta", "situ_linear"),
        ("routed_scaling_factor", "routed_scale"),
    ];
    for (from, to) in floats {
        if let Some(v) = t.get(from) {
            let f = match v {
                serde_json::Value::Number(n) => n.as_f64().ok_or(Error::BadConfig)?,
                _ => return Err(Error::BadConfig),
            };
            match to {
                "eps" => c.eps = f as f32,
                "situ_beta" => c.situ_beta = f as f32,
                "situ_linear" => c.situ_linear = f as f32,
                "routed_scale" => c.routed_scale = f as f32,
                _ => unreachable!("the pairs name every field"),
            }
        }
    }
    c.shared_inter = c.moe_inter
        * t.get("num_shared_experts")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
    if let Some(la) = t.get("linear_attn_config") {
        let o = la.as_object().ok_or(Error::BadConfig)?;
        c.kda_heads = o
            .get("num_heads")
            .and_then(|v| v.as_u64())
            .ok_or(Error::BadConfig)? as u32;
        c.kda_dim = o
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .ok_or(Error::BadConfig)? as u32;
        c.conv = o
            .get("short_conv_kernel_size")
            .and_then(|v| v.as_u64())
            .ok_or(Error::BadConfig)? as u32;
        if let Some(v) = o.get("gate_lower_bound") {
            c.lower_bound = v.as_f64().ok_or(Error::BadConfig)? as f32;
        }
        c.full_attn = HashSet::new();
        for v in o
            .get("full_attn_layers")
            .and_then(|v| v.as_array())
            .ok_or(Error::BadConfig)?
        {
            let i = v.as_u64().ok_or(Error::BadConfig)? as u32;
            c.full_attn.insert(i - 1);
        }
    }
    if c.layers > 128 {
        return Err(Error::TooManyLayers);
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// K3's defaults: 69 KDA and 24 MLA layers, layer 0 KDA, layers 3 and
    /// 92 MLA (upstream config.zig's test).
    #[test]
    fn k3_defaults_name_the_kinds() {
        let c = Config::default();
        assert_eq!(69, c.count_kind(Kind::Kda));
        assert_eq!(24, c.count_kind(Kind::Mla));
        assert_eq!(Kind::Kda, c.kind(0));
        assert_eq!(Kind::Mla, c.kind(3));
        assert_eq!(Kind::Mla, c.kind(92));
        assert_eq!(Kind::Mla, c.kind(91));
        assert_eq!(23, c.kind_index(92));
        assert_eq!(8, c.blocks_before(85));
    }
}
