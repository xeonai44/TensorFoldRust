//! Public index admission proves required tensor names and safe shard
//! basenames before payload headers are available.
//!
//! Port of `zig/src/families/flashnext/index.zig` (122 lines).

use crate::config::{Config, Kind};
use serde_json::Value;

/// Upstream: index.zig:6  Check — the name walk over the weight map.
struct Check<'c> {
    map: &'c serde_json::Map<String, Value>,
    names: usize,
    runtime: Option<&'c Config>,
}

impl<'c> Check<'c> {
    /// Why an index refused.
    fn missing() -> crate::config::Error {
        crate::config::Error::MissingFlashField
    }

    /// Upstream: index.zig:11  take.
    fn take(&mut self, name: &str) -> Result<(), crate::config::Error> {
        if !self.map.contains_key(name) {
            return Err(Self::missing());
        }
        self.names += 1;
        Ok(())
    }

    /// Upstream: index.zig:16  part.
    fn part(&mut self, stem: &str, suffix: &str) -> Result<(), crate::config::Error> {
        self.take(&format!("{stem}.{suffix}"))
    }

    /// Upstream: index.zig:20  matrix.
    fn matrix(&mut self, stem: &str) -> Result<(), crate::config::Error> {
        self.part(stem, "weight")?;
        let scales = self.map.contains_key(&format!("{stem}.scales"));
        let biases = self.map.contains_key(&format!("{stem}.biases"));
        if scales != biases {
            return Err(crate::config::Error::MissingFlashField);
        }
        if scales {
            if let Some(cfg) = self.runtime {
                // a runtime matrix without the supported 6-bit/32 spec is
                // the kernel refusal (upstream's `orelse return
                // error.UnsupportedFlashAffineKernel`)
                let spec = cfg.quantization(stem)?.ok_or(crate::config::Error::Affine(
                    crate::affine::Error::UnsupportedFlashAffineKernel,
                ))?;
                spec.check_flash_kernel()?;
            }
            self.part(stem, "scales")?;
            self.part(stem, "biases")?;
        }
        Ok(())
    }

    /// Upstream: index.zig:34  proj.
    fn proj(&mut self, stem: &str, suffix: &str) -> Result<(), crate::config::Error> {
        self.matrix(&format!("{stem}.{suffix}"))
    }

    /// Upstream: index.zig:38  hc.
    fn hc(&mut self, stem: &str, inject: bool) -> Result<(), crate::config::Error> {
        self.part(stem, "hc_norm.weight")?;
        for suffix in ["input_mix_weight_down", "input_mix_weight_up"] {
            self.proj(stem, suffix)?;
        }
        if inject {
            self.proj(stem, "block_inject_weight")?;
        }
        Ok(())
    }

    /// Upstream: index.zig:44  layer.
    fn layer(&mut self, stem: &str, kind: Kind) -> Result<(), crate::config::Error> {
        for suffix in ["attn_hyper_connection", "mlp_hyper_connection"] {
            self.hc(&format!("{stem}.{suffix}"), true)?;
        }
        for suffix in [
            "mlp.gate",
            "mlp.shared_expert_gate",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
            "mlp.switch_mlp.gate_proj",
            "mlp.switch_mlp.up_proj",
            "mlp.switch_mlp.down_proj",
        ] {
            self.proj(stem, suffix)?;
        }
        if kind == Kind::LinearAttention {
            for suffix in [
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_b",
                "linear_attn.in_proj_a",
                "linear_attn.out_proj",
            ] {
                self.proj(stem, suffix)?;
            }
            for suffix in [
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.conv1d.weight",
                "linear_attn.norm.weight",
            ] {
                self.part(stem, suffix)?;
            }
        } else {
            for suffix in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.indexer.index_qk_proj",
            ] {
                self.proj(stem, suffix)?;
            }
            for suffix in [
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.indexer.q_layernorm.weight",
                "self_attn.indexer.k_layernorm.weight",
            ] {
                self.part(stem, suffix)?;
            }
        }
        Ok(())
    }

    /// Upstream: index.zig:66  ple.
    fn ple(&mut self, stem: &str, shards: usize, spelling: &str) -> Result<(), crate::config::Error> {
        for suffix in [
            "conv1d.weight",
            "norm_conv.weight",
            "norm_key.weight",
            "norm_query.weight",
            "ple_embedding.layer_multipliers",
            "ple_embedding.ngram_heads_offsets",
            "ple_embedding.ngram_heads_vocab_sizes",
        ] {
            self.part(stem, suffix)?;
        }
        self.proj(stem, "key_proj")?;
        self.proj(stem, "value_proj")?;
        for i in 0..shards {
            self.proj(stem, &format!("ple_embedding.ngram_embedding.{spelling}{i}"))?;
        }
        Ok(())
    }
}

/// The index's spelling of its n-gram table shards, `shard_N` when a
/// `shard_0` is listed, else oMLX's `shards.N`.
///
/// Upstream: index.zig:79  ngramSpelling.
pub fn ngram_spelling(map: &serde_json::Map<String, Value>) -> &'static str {
    for name in map.keys() {
        if name.ends_with(".ngram_embedding.shard_0.weight") {
            return "shard_";
        }
    }
    "shards."
}

/// Upstream: index.zig:86  Inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inventory {
    pub tensor_names: usize,
    pub required_names: usize,
    pub shards: usize,
    pub headers_verified: bool,
}

/// Upstream: index.zig:89  admit.
pub fn admit(bytes: &[u8], config: &Config) -> Result<Inventory, IndexError> {
    admit_with(bytes, config, false)
}

/// Runtime kernels consume only six-bit/group-32 text matrices, unlike the
/// generic pack metadata reader.
///
/// Upstream: index.zig:93  admitRuntime.
pub fn admit_runtime(bytes: &[u8], config: &Config) -> Result<Inventory, IndexError> {
    config.global_affine.check_flash_kernel()?;
    admit_with(bytes, config, true)
}

/// Why an index refused.
#[derive(Debug, PartialEq)]
pub enum IndexError {
    InvalidFlashIndex,
    UnsafeFlashShard,
    Config(crate::config::Error),
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::InvalidFlashIndex => write!(f, "invalid flash index"),
            IndexError::UnsafeFlashShard => write!(f, "an unsafe flash shard name"),
            IndexError::Config(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for IndexError {}

impl From<crate::affine::Error> for IndexError {
    fn from(e: crate::affine::Error) -> IndexError {
        IndexError::Config(crate::config::Error::Affine(e))
    }
}

impl From<crate::config::Error> for IndexError {
    fn from(e: crate::config::Error) -> IndexError {
        IndexError::Config(e)
    }
}

/// Upstream: index.zig:99  admitWith.
fn admit_with(bytes: &[u8], config: &Config, runtime: bool) -> Result<Inventory, IndexError> {
    let p: Value = serde_json::from_slice(bytes).map_err(|_| IndexError::InvalidFlashIndex)?;
    if !p.is_object() {
        return Err(IndexError::InvalidFlashIndex);
    }
    let map = p
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or(IndexError::InvalidFlashIndex)?;
    if map.is_empty() {
        return Err(IndexError::InvalidFlashIndex);
    }
    let mut files: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for file in map.values() {
        let Some(name) = file.as_str() else {
            return Err(IndexError::UnsafeFlashShard);
        };
        if name.is_empty()
            || name.starts_with('.')
            || name.contains(['/', '\\'])
            || !name.ends_with(".safetensors")
        {
            return Err(IndexError::UnsafeFlashShard);
        }
        files.insert(name);
    }
    let mut c = Check { map, names: 0, runtime: if runtime { Some(config) } else { None } };
    let spelling = ngram_spelling(map); // every shard is checked under this one, so an index mixing the two is refused
    c.matrix("language_model.model.embed_tokens")?;
    c.matrix("language_model.lm_head")?;
    c.hc("language_model.model.hyper_connection_mixer", false)?;
    for i in 0..config.layers {
        let layer = format!("language_model.model.layers.{i}");
        c.layer(&layer, config.kind(i)?)?;
        if config.ple[i] {
            c.ple(&format!("{layer}.ple"), config.ngram_shards, spelling)?;
        }
    }
    if config.mtp.layers > 0 {
        for suffix in ["fc_embedding", "fc_hidden"] {
            c.proj("language_model.mtp", suffix)?;
        }
        for suffix in ["pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"] {
            c.part("language_model.mtp", suffix)?;
        }
        c.hc("language_model.mtp.hyper_connection_mixer", false)?;
        for i in 0..config.mtp.layers {
            c.layer(&format!("language_model.mtp.layers.{i}"), config.mtp.kinds[i])?;
        }
    }
    Ok(Inventory {
        tensor_names: map.len(),
        required_names: c.names,
        shards: files.len(),
        headers_verified: false,
    })
}
