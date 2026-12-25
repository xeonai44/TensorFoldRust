//! DeepSeek-V4.1-Flash text config (config.json -> text_config) and the
//! per-layer CSA2 topology.
//!
//! Port of `zig/src/families/deepseek_v41/config.zig` (508 lines), with
//! `config_number.zig` and `checkpoint_metadata.zig` read through their
//! existing modules.

use std::path::Path;

use serde_json::{Map, Value};

pub use crate::config_number::unsigned;

use crate::config_number::Error as NumberError;
use crate::checkpoint_metadata;
use crate::config_number::number_text;

/// Fixed-capacity id lists of the config (layers, sources, Engram tables);
/// the release's longest has 43 entries.
///
/// Upstream: `config.zig:5  pub fn List`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct List<T, const CAP: usize> {
    pub buf: Vec<T>,
}

impl<T, const CAP: usize> Default for List<T, CAP> {
    fn default() -> Self {
        List { buf: Vec::new() }
    }
}

impl<T: Clone, const CAP: usize> List<T, CAP> {
    /// Upstream: `config.zig:11  List.of`.
    #[must_use]
    pub fn of(values: &[T]) -> List<T, CAP> {
        let mut s = List::default();
        for v in values {
            // upstream catches the fixed capacity here; callers stay within CAP
            let _ = s.push(v.clone());
        }
        s
    }

    /// Upstream: `config.zig:17  List.push`.
    pub fn push(&mut self, v: T) -> Result<(), ConfigError> {
        if self.buf.len() == CAP {
            return Err(ConfigError::ConfigListTooLong);
        }
        self.buf.push(v);
        Ok(())
    }

    /// Upstream: `config.zig:23  List.items`.
    #[must_use]
    pub fn items(&self) -> &[T] {
        &self.buf
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

impl<T: PartialEq, const CAP: usize> List<T, CAP> {
    /// Upstream: `config.zig:27  List.contains`.
    #[must_use]
    pub fn contains(&self, v: &T) -> bool {
        self.buf.contains(v)
    }
}

pub type Ids = List<u32, 64>;

/// Upstream: `config.zig:41  pub const Rope`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub compress_theta: f64,
    pub factor: f64,
    pub original_max_positions: u64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub max_positions: u64,
    pub yarn: bool,
}

impl Default for Rope {
    fn default() -> Self {
        Rope {
            theta: 10000.0,
            compress_theta: 160000.0,
            factor: 16.0,
            original_max_positions: 65536,
            beta_fast: 32.0,
            beta_slow: 1.0,
            max_positions: 1_048_576,
            yarn: true,
        }
    }
}

/// The attention a layer runs: sliding window only, KV source + indexer,
/// own indexer on a source's keys, or reuse.
///
/// Upstream: `config.zig:54  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Swa,
    Full,
    Reindex,
    Reuse,
}

/// How the checkpoint stores its weights: the EXL3 trellises or the
/// release's own FP8 blocks and MXFP4 experts.
///
/// Upstream: `config.zig:56  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Exl3,
    ReleaseFp8,
}

/// Why the config is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadConfig,
    MissingField,
    UnsupportedCheckpoint,
    UnsupportedScoring,
    UnsupportedArchitecture,
    UnsupportedCacheLayout,
    ConfigListTooLong,
}

impl ConfigError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ConfigError::BadConfig => "BadConfig",
            ConfigError::MissingField => "MissingField",
            ConfigError::UnsupportedCheckpoint => "UnsupportedCheckpoint",
            ConfigError::UnsupportedScoring => "UnsupportedScoring",
            ConfigError::UnsupportedArchitecture => "UnsupportedArchitecture",
            ConfigError::UnsupportedCacheLayout => "UnsupportedCacheLayout",
            ConfigError::ConfigListTooLong => "ConfigListTooLong",
        }
    }
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for ConfigError {}

impl From<NumberError> for ConfigError {
    fn from(_: NumberError) -> Self {
        ConfigError::BadConfig
    }
}

impl From<checkpoint_metadata::Error> for ConfigError {
    fn from(err: checkpoint_metadata::Error) -> Self {
        match err {
            checkpoint_metadata::Error::BadConfig => ConfigError::BadConfig,
            checkpoint_metadata::Error::MissingField => ConfigError::MissingField,
            checkpoint_metadata::Error::UnsupportedCheckpoint => {
                ConfigError::UnsupportedCheckpoint
            }
        }
    }
}

/// Upstream: `config.zig:57  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// how the checkpoint stores its weights; the release's own format is
    /// admitted beside the EXL3 trellises
    pub format: Format,
    pub vocab: u32,
    pub hidden: u32,
    pub layers: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub q_lora: u32,
    pub o_lora: u32,
    pub o_groups: u32,
    pub eps: f32,
    pub window: u32,
    pub experts: u32,
    pub shared_experts: u32,
    pub topk: u32,
    pub expert_width: u32,
    pub routed_scale: f32,
    pub norm_topk: bool,
    pub swiglu_limit: f32,
    pub compress_ratios: Ids,
    pub kv_sources: Ids,
    pub index_sources: Ids,
    pub index_heads: u32,
    pub index_dim: u32,
    pub index_topk: u32,
    pub candidate_source: i64,
    pub candidate_blocks: u32,
    pub candidate_block_size: u32,
    pub hc_mult: u32,
    pub hc_sinkhorn_iters: u32,
    pub hc_eps: f32,
    pub hc_post_alpha: f32,
    pub engram_layers: Ids,
    pub engram_rows: List<u64, 8>,
    pub engram_max_ngram: u32,
    pub engram_vocab: u64,
    pub engram_heads: u32,
    pub engram_head_dim: u32,
    pub engram_pad: u32,
    pub engram_compressed_vocab: u32,
    pub engram_gate_clamp: f32,
    pub mtp_layers: u32,
    pub dspark_block: u32,
    pub dspark_noise_token: u32,
    pub dspark_targets: Ids,
    pub dspark_markov_rank: u32,
    pub dspark_experts: u32,
    pub dspark_topk: u32,
    pub rope: Rope,
    pub engram_table_dir: List<u8, 4096>,
    pub bos: u32,
    pub eos: u32,
    /// the release vocabulary's </think>, দ and  thinking
    pub user: u32,
    pub assistant: u32,
    pub think_open: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            format: Format::Exl3,
            vocab: 129_280,
            hidden: 5120,
            layers: 40,
            heads: 64,
            head_dim: 512,
            rope_dim: 64,
            q_lora: 1280,
            o_lora: 1024,
            o_groups: 8,
            eps: 1e-20,
            window: 128,
            experts: 384,
            shared_experts: 1,
            topk: 6,
            expert_width: 2304,
            routed_scale: 1.5,
            norm_topk: true,
            swiglu_limit: 10.0,
            compress_ratios: Ids::of(&[
                0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
            ]),
            kv_sources: Ids::of(&[2, 8, 14, 20]),
            index_sources: Ids::of(&[2, 8, 14, 20, 24, 28, 32, 36]),
            index_heads: 32,
            index_dim: 128,
            index_topk: 512,
            candidate_source: 20,
            candidate_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            hc_post_alpha: 2.0,
            engram_layers: Ids::of(&[1, 14]),
            engram_rows: List::of(&[384_006_168, 384_016_682]),
            engram_max_ngram: 4,
            engram_vocab: 16_000_000,
            engram_heads: 8,
            engram_head_dim: 256,
            engram_pad: 2,
            engram_compressed_vocab: 99_092,
            engram_gate_clamp: 1e-6,
            mtp_layers: 3,
            dspark_block: 5,
            dspark_noise_token: 128_799,
            dspark_targets: Ids::of(&[37, 38, 39]),
            dspark_markov_rank: 256,
            dspark_experts: 128,
            dspark_topk: 3,
            rope: Rope::default(),
            engram_table_dir: List::default(),
            bos: 0,
            eos: 1,
            user: 128_803,
            assistant: 128_804,
            think_open: 128_821,
        }
    }
}

impl Config {
    /// config.json in `dir`.
    ///
    /// Upstream: `config.zig:129  Config.read`.
    pub fn read(dir: &Path) -> Result<Config, ConfigError> {
        let bytes = std::fs::read(dir.join("config.json")).map_err(|_| ConfigError::BadConfig)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| ConfigError::BadConfig)?;
        Config::parse(text)
    }

    /// How far a config.json is read: a full checkpoint, asset metadata, or
    /// a small backend checkpoint's shapes.
    ///
    /// Upstream: `config.zig:134  Config.parse`.
    pub fn parse(json: &str) -> Result<Config, ConfigError> {
        Config::parse_with(json, Check::Checkpoint)
    }

    /// CPU asset generation checks release geometry without admitting the
    /// checkpoint's matrix representation.
    ///
    /// Upstream: `config.zig:139  Config.parseMetadata`.
    pub fn parse_metadata(json: &str) -> Result<Config, ConfigError> {
        Config::parse_with(json, Check::Metadata)
    }

    /// As `parse`, the release's shapes not required: a small checkpoint of
    /// the same format (a backend's smoke test).
    ///
    /// Upstream: `config.zig:144  Config.parseShapes`.
    pub fn parse_shapes(json: &str) -> Result<Config, ConfigError> {
        Config::parse_with(json, Check::Shapes)
    }

    fn parse_with(json: &str, check: Check) -> Result<Config, ConfigError> {
        let parsed: Value =
            serde_json::from_str(json).map_err(|_| ConfigError::BadConfig)?;
        let top = parsed.as_object().ok_or(ConfigError::BadConfig)?;
        let text = match top.get("text_config") {
            Some(t) => t.as_object().ok_or(ConfigError::BadConfig)?,
            None => top,
        };
        // The exporter uses only the canonical checked pad field. Legacy
        // aliases are refused at either level.
        if top.contains_key("engram_pad_id") || text.contains_key("engram_pad_id") {
            return Err(ConfigError::BadConfig);
        }
        let mut c = Config::default();
        let ints: [(&str, &str); 34] = [
            ("vocab", "vocab_size"),
            ("hidden", "hidden_size"),
            ("layers", "num_hidden_layers"),
            ("heads", "num_attention_heads"),
            ("head_dim", "head_dim"),
            ("rope_dim", "qk_rope_head_dim"),
            ("q_lora", "q_lora_rank"),
            ("o_lora", "o_lora_rank"),
            ("o_groups", "o_groups"),
            ("window", "sliding_window"),
            ("experts", "n_routed_experts"),
            ("shared_experts", "n_shared_experts"),
            ("topk", "num_experts_per_tok"),
            ("expert_width", "moe_intermediate_size"),
            ("index_heads", "index_n_heads"),
            ("index_dim", "index_head_dim"),
            ("index_topk", "index_topk"),
            ("candidate_source", "candidate_source_layer_id"),
            ("candidate_blocks", "candidate_topk_blocks"),
            ("candidate_block_size", "candidate_block_size"),
            ("hc_mult", "hc_mult"),
            ("hc_sinkhorn_iters", "hc_sinkhorn_iters"),
            ("engram_max_ngram", "engram_max_ngram_size"),
            ("engram_vocab", "engram_vocab_size"),
            ("engram_heads", "engram_n_heads"),
            ("engram_head_dim", "engram_head_dim"),
            ("engram_pad", "engram_pad_token_id"),
            ("engram_compressed_vocab", "engram_compressed_vocab_size"),
            ("mtp_layers", "num_nextn_predict_layers"),
            ("dspark_block", "dspark_block_size"),
            ("dspark_noise_token", "dspark_noise_token_id"),
            ("dspark_markov_rank", "dspark_markov_rank"),
            ("dspark_experts", "dspark_n_routed_experts"),
            ("dspark_topk", "dspark_num_experts_per_tok"),
        ];
        for (field, key) in ints {
            if let Some(v) = text.get(key) {
                let n = int_as_u64(v)?;
                match field {
                    "vocab" => c.vocab = to_u32(n)?,
                    "hidden" => c.hidden = to_u32(n)?,
                    "layers" => c.layers = to_u32(n)?,
                    "heads" => c.heads = to_u32(n)?,
                    "head_dim" => c.head_dim = to_u32(n)?,
                    "rope_dim" => c.rope_dim = to_u32(n)?,
                    "q_lora" => c.q_lora = to_u32(n)?,
                    "o_lora" => c.o_lora = to_u32(n)?,
                    "o_groups" => c.o_groups = to_u32(n)?,
                    "window" => c.window = to_u32(n)?,
                    "experts" => c.experts = to_u32(n)?,
                    "shared_experts" => c.shared_experts = to_u32(n)?,
                    "topk" => c.topk = to_u32(n)?,
                    "expert_width" => c.expert_width = to_u32(n)?,
                    "index_heads" => c.index_heads = to_u32(n)?,
                    "index_dim" => c.index_dim = to_u32(n)?,
                    "index_topk" => c.index_topk = to_u32(n)?,
                    "candidate_source" => c.candidate_source = to_i64(n)?,
                    "candidate_blocks" => c.candidate_blocks = to_u32(n)?,
                    "candidate_block_size" => c.candidate_block_size = to_u32(n)?,
                    "hc_mult" => c.hc_mult = to_u32(n)?,
                    "hc_sinkhorn_iters" => c.hc_sinkhorn_iters = to_u32(n)?,
                    "engram_max_ngram" => c.engram_max_ngram = to_u32(n)?,
                    "engram_vocab" => c.engram_vocab = n,
                    "engram_heads" => c.engram_heads = to_u32(n)?,
                    "engram_head_dim" => c.engram_head_dim = to_u32(n)?,
                    "engram_pad" => c.engram_pad = to_u32(n)?,
                    "engram_compressed_vocab" => c.engram_compressed_vocab = to_u32(n)?,
                    "mtp_layers" => c.mtp_layers = to_u32(n)?,
                    "dspark_block" => c.dspark_block = to_u32(n)?,
                    "dspark_noise_token" => c.dspark_noise_token = to_u32(n)?,
                    "dspark_markov_rank" => c.dspark_markov_rank = to_u32(n)?,
                    "dspark_experts" => c.dspark_experts = to_u32(n)?,
                    "dspark_topk" => c.dspark_topk = to_u32(n)?,
                    _ => unreachable!(),
                }
            }
        }
        let floats: [(&str, &str); 6] = [
            ("eps", "rms_norm_eps"),
            ("routed_scale", "routed_scaling_factor"),
            ("swiglu_limit", "swiglu_limit"),
            ("hc_eps", "hc_eps"),
            ("hc_post_alpha", "hc_post_alpha"),
            ("engram_gate_clamp", "engram_gate_clamp"),
        ];
        for (field, key) in floats {
            if let Some(v) = text.get(key) {
                let x = float(v)? as f32;
                match field {
                    "eps" => c.eps = x,
                    "routed_scale" => c.routed_scale = x,
                    "swiglu_limit" => c.swiglu_limit = x,
                    "hc_eps" => c.hc_eps = x,
                    "hc_post_alpha" => c.hc_post_alpha = x,
                    "engram_gate_clamp" => c.engram_gate_clamp = x,
                    _ => unreachable!(),
                }
            }
        }
        if let Some(v) = text.get("norm_topk_prob") {
            c.norm_topk = v.as_bool().ok_or(ConfigError::BadConfig)?;
        }
        let lists: [(&str, &str); 6] = [
            ("compress_ratios", "compress_ratios"),
            ("kv_sources", "kv_source_layer_ids"),
            ("index_sources", "index_source_layer_ids"),
            ("engram_layers", "engram_layer_ids"),
            ("dspark_targets", "dspark_target_layer_ids"),
            ("engram_rows", "engram_num_embeddings"),
        ];
        for (field, key) in lists {
            if let Some(v) = text.get(key) {
                match field {
                    "compress_ratios" => c.compress_ratios = list_ids(v)?,
                    "kv_sources" => c.kv_sources = list_ids(v)?,
                    "index_sources" => c.index_sources = list_ids(v)?,
                    "engram_layers" => c.engram_layers = list_ids(v)?,
                    "dspark_targets" => c.dspark_targets = list_ids(v)?,
                    "engram_rows" => c.engram_rows = list_rows(v)?,
                    _ => unreachable!(),
                }
            }
        }
        if let Some(v) = text.get("scoring_func") {
            if v.as_str() != Some("sqrtsoftplus") {
                return Err(ConfigError::UnsupportedScoring);
            }
        }
        if let Some(v) = text.get("topk_method") {
            if v.as_str() != Some("noaux_tc") {
                return Err(ConfigError::UnsupportedScoring);
            }
        }
        c.rope = rope(text)?;
        if let Some(v) = top.get("bos_token_id") {
            c.bos = to_u32(int_as_u64(v)?)?;
        }
        if let Some(v) = top.get("eos_token_id") {
            c.eos = to_u32(int_as_u64(v)?)?;
        }
        if let Some(v) = top.get("engram_table_dir") {
            if !v.is_null() {
                let s = v.as_str().ok_or(ConfigError::BadConfig)?;
                for byte in s.bytes() {
                    c.engram_table_dir
                        .push(byte)
                        .map_err(|_| ConfigError::ConfigListTooLong)?;
                }
            }
        }
        c.validate()?;
        match check {
            Check::Checkpoint => c.format = require_checkpoint(top, text)?,
            Check::Metadata => require_metadata(top, text)?,
            Check::Shapes => c.format = require_format(top)?,
        }
        if check != Check::Shapes {
            c.validate_release()?;
        }
        Ok(c)
    }

    /// Shapes the kernels and the loader assume; a release that breaks one
    /// is refused before any allocation.
    ///
    /// Upstream: `config.zig:212  Config.validate`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.o_groups == 0
            || self.heads == 0
            || self.hidden == 0
            || self.vocab == 0
            || self.expert_width == 0
            || self.layers == 0
            || self.layers > 64
            || self.mtp_layers > 64 - self.layers
            || self.engram_max_ngram < 2
            || self.engram_max_ngram > 8
            || self.engram_heads == 0
            || self.engram_heads > 64 / (self.engram_max_ngram - 1)
            || self.engram_layers.len() > 4
            || self.engram_pad >= self.vocab
            || self.bos >= self.vocab
            || self.eos >= self.vocab
            || self.topk == 0
            || self.experts == 0
            || self.head_dim == 0
            || self.window == 0
        {
            return Err(ConfigError::BadConfig);
        }
        for v in [
            self.eps,
            self.hc_eps,
            self.engram_gate_clamp,
            self.routed_scale,
            self.swiglu_limit,
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(ConfigError::BadConfig);
            }
        }
        for v in [
            self.rope.theta,
            self.rope.compress_theta,
            self.rope.factor,
            self.rope.beta_fast,
            self.rope.beta_slow,
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(ConfigError::BadConfig);
            }
        }
        if self.hidden % 128 != 0 || self.expert_width % 128 != 0 || self.vocab % 128 != 0 {
            return Err(ConfigError::BadConfig);
        }
        if self.heads % self.o_groups != 0 || self.rope_dim > self.head_dim || self.topk > self.experts
        {
            return Err(ConfigError::BadConfig);
        }
        if self.dspark_topk > self.dspark_experts && self.dspark_experts != 0 {
            return Err(ConfigError::BadConfig);
        }
        if self.compress_ratios.len() < self.layers as usize {
            return Err(ConfigError::BadConfig);
        }
        for &r in self.compress_ratios.items() {
            if r > 2 {
                return Err(ConfigError::BadConfig);
            }
        }
        for &s in self.kv_sources.items() {
            if s >= self.layers || self.compress_ratio(s) == 0 {
                return Err(ConfigError::BadConfig);
            }
        }
        for &s in self.index_sources.items() {
            if s >= self.layers || self.compress_ratio(s) == 0 {
                return Err(ConfigError::BadConfig);
            }
        }
        if self.engram_layers.len() != self.engram_rows.len() {
            return Err(ConfigError::BadConfig);
        }
        // every compressed layer needs a KV source and an index source at or
        // before it
        for l in 0..self.layers {
            if self.compress_ratio(l) > 0
                && (self.kv_source(l).is_none() || self.index_source(l).is_none())
            {
                return Err(ConfigError::BadConfig);
            }
        }
        Ok(())
    }

    /// Shared release capability; small logical fixtures are constructed
    /// explicitly with tiny().
    ///
    /// Upstream: `config.zig:243  Config.validateRelease`.
    pub fn validate_release(&self) -> Result<(), ConfigError> {
        self.validate()?;
        let release = Config::default();
        // Scalar fields the kernels and loader rely on keep the release values.
        let scalars_match = self.vocab == release.vocab
            && self.hidden == release.hidden
            && self.layers == release.layers
            && self.heads == release.heads
            && self.head_dim == release.head_dim
            && self.rope_dim == release.rope_dim
            && self.q_lora == release.q_lora
            && self.o_lora == release.o_lora
            && self.o_groups == release.o_groups
            && self.window == release.window
            && self.experts == release.experts
            && self.shared_experts == release.shared_experts
            && self.topk == release.topk
            && self.expert_width == release.expert_width
            && self.routed_scale == release.routed_scale
            && self.norm_topk == release.norm_topk
            && self.swiglu_limit == release.swiglu_limit
            && self.index_heads == release.index_heads
            && self.index_dim == release.index_dim
            && self.index_topk == release.index_topk
            && self.candidate_source == release.candidate_source
            && self.candidate_blocks == release.candidate_blocks
            && self.candidate_block_size == release.candidate_block_size
            && self.hc_mult == release.hc_mult
            && self.hc_sinkhorn_iters == release.hc_sinkhorn_iters
            && self.hc_post_alpha == release.hc_post_alpha
            && self.engram_max_ngram == release.engram_max_ngram
            && self.engram_vocab == release.engram_vocab
            && self.engram_heads == release.engram_heads
            && self.engram_head_dim == release.engram_head_dim
            && self.engram_pad == release.engram_pad
            && self.engram_compressed_vocab == release.engram_compressed_vocab
            && self.mtp_layers == release.mtp_layers
            && self.dspark_block == release.dspark_block
            && self.dspark_noise_token == release.dspark_noise_token
            && self.dspark_markov_rank == release.dspark_markov_rank
            && self.dspark_experts == release.dspark_experts
            && self.dspark_topk == release.dspark_topk
            && self.bos == release.bos
            && self.eos == release.eos;
        if !scalars_match {
            return Err(ConfigError::UnsupportedArchitecture);
        }
        // Cache layout lists are part of the shared release capability.
        let lists_match = self.compress_ratios.items() == release.compress_ratios.items()
            && self.kv_sources.items() == release.kv_sources.items()
            && self.index_sources.items() == release.index_sources.items()
            && self.engram_layers.items() == release.engram_layers.items()
            && self.dspark_targets.items() == release.dspark_targets.items()
            && self.engram_rows.items() == release.engram_rows.items();
        if !lists_match {
            return Err(ConfigError::UnsupportedCacheLayout);
        }
        if !self.rope.yarn
            || self.rope.factor != 16.0
            || self.rope.original_max_positions != 65_536
            || self.rope.max_positions != 1_048_576
            || self.rope.theta <= 1.0
            || self.rope.compress_theta <= 1.0
        {
            return Err(ConfigError::UnsupportedArchitecture);
        }
        Ok(())
    }

    /// Layers the forward runs: the backbone, then the DSpark blocks
    /// (checkpoint mtp.*).
    ///
    /// Upstream: `config.zig:264  Config.allLayers`.
    #[must_use]
    pub fn all_layers(&self) -> u32 {
        self.layers + self.mtp_layers
    }

    /// Upstream: `config.zig:268  Config.compressRatio`.
    #[must_use]
    pub fn compress_ratio(&self, layer: u32) -> u32 {
        self.compress_ratios
            .buf
            .get(layer as usize)
            .copied()
            .unwrap_or(0)
    }

    /// Upstream: `config.zig:272  Config.isBackbone`.
    #[must_use]
    pub fn is_backbone(&self, layer: u32) -> bool {
        layer < self.layers
    }

    fn latest(sources: &Ids, compress: impl Fn(u32) -> u32, layer: u32) -> Option<u32> {
        if compress(layer) == 0 {
            return None;
        }
        let mut best = None;
        for &s in sources.items() {
            if s <= layer && best.is_none_or(|b| s > b) {
                best = Some(s);
            }
        }
        best
    }

    /// Upstream: `config.zig:287  Config.kvSource`.
    #[must_use]
    pub fn kv_source(&self, layer: u32) -> Option<u32> {
        Self::latest(&self.kv_sources, |l| self.compress_ratio(l), layer)
    }

    /// Upstream: `config.zig:291  Config.indexSource`.
    #[must_use]
    pub fn index_source(&self, layer: u32) -> Option<u32> {
        Self::latest(&self.index_sources, |l| self.compress_ratio(l), layer)
    }

    /// Upstream: `config.zig:295  Config.isKvSource`.
    #[must_use]
    pub fn is_kv_source(&self, layer: u32) -> bool {
        self.is_backbone(layer) && self.kv_sources.contains(&layer)
    }

    /// Upstream: `config.zig:299  Config.isIndexSource`.
    #[must_use]
    pub fn is_index_source(&self, layer: u32) -> bool {
        self.is_backbone(layer) && self.index_sources.contains(&layer)
    }

    /// Upstream: `config.zig:303  Config.isCandidateSource`.
    #[must_use]
    pub fn is_candidate_source(&self, layer: u32) -> bool {
        self.candidate_source == i64::from(layer) && self.candidate_blocks > 0
    }

    /// Upstream: `config.zig:307  Config.usesCandidates`.
    #[must_use]
    pub fn uses_candidates(&self, layer: u32) -> bool {
        self.is_index_source(layer)
            && self.candidate_blocks > 0
            && self.candidate_source >= 0
            && self.candidate_source < i64::from(layer)
    }

    /// Upstream: `config.zig:311  Config.mode`.
    #[must_use]
    pub fn mode(&self, layer: u32) -> Mode {
        if self.compress_ratio(layer) == 0 {
            return Mode::Swa;
        }
        if self.is_kv_source(layer) {
            return Mode::Full;
        }
        if self.is_index_source(layer) {
            return Mode::Reindex;
        }
        Mode::Reuse
    }

    /// Upstream: `config.zig:318  Config.isEngram`.
    #[must_use]
    pub fn is_engram(&self, layer: u32) -> bool {
        self.engram_layers.contains(&layer)
    }

    /// (routed experts, experts a token) of a backbone layer or a DSpark block.
    ///
    /// Upstream: `config.zig:323  Config.expertsOf`.
    #[must_use]
    pub fn experts_of(&self, layer: u32) -> (u32, u32) {
        if self.is_backbone(layer) {
            return (self.experts, self.topk);
        }
        (
            if self.dspark_experts != 0 {
                self.dspark_experts
            } else {
                self.experts
            },
            if self.dspark_topk != 0 {
                self.dspark_topk
            } else {
                self.topk
            },
        )
    }

    /// Engram's hash columns: (max n-gram - 1) x heads.
    ///
    /// Upstream: `config.zig:330  Config.hashCols`.
    #[must_use]
    pub fn hash_cols(&self) -> u32 {
        (self.engram_max_ngram - 1) * self.engram_heads
    }

    /// A small config with every V4.1 mechanism; split widths are 256 so TP=2
    /// keeps 128-value blocks.
    ///
    /// Upstream: `config.zig:339  pub fn tiny`.
    #[must_use]
    pub fn tiny() -> Config {
        Config {
            vocab: 256,
            hidden: 256,
            layers: 8,
            heads: 4,
            head_dim: 64,
            rope_dim: 8,
            q_lora: 32,
            o_lora: 128,
            o_groups: 2,
            eps: 1e-6,
            window: 4,
            experts: 8,
            topk: 2,
            expert_width: 256,
            compress_ratios: Ids::of(&[0, 0, 2, 2, 1, 1, 1, 1, 0, 0]),
            kv_sources: Ids::of(&[2, 4]),
            index_sources: Ids::of(&[2, 4, 6]),
            index_heads: 2,
            index_dim: 16,
            index_topk: 3,
            candidate_source: 4,
            candidate_blocks: 2,
            candidate_block_size: 2,
            engram_layers: Ids::of(&[1]),
            engram_rows: List::of(&[0]),
            engram_max_ngram: 3,
            engram_vocab: 31,
            engram_heads: 2,
            engram_head_dim: 8,
            engram_compressed_vocab: 50,
            mtp_layers: 2,
            dspark_block: 3,
            dspark_noise_token: 96,
            user: 199,
            assistant: 200,
            think_open: 201,
            dspark_targets: Ids::of(&[5, 6, 7]),
            dspark_markov_rank: 8,
            dspark_experts: 4,
            dspark_topk: 2,
            rope: Rope {
                factor: 4.0,
                original_max_positions: 64,
                max_positions: 256,
                ..Rope::default()
            },
            ..Config::default()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    Checkpoint,
    Metadata,
    Shapes,
}

fn int_as_u64(v: &Value) -> Result<u64, ConfigError> {
    unsigned::<u64>(v).map_err(|_| ConfigError::BadConfig)
}

fn to_u32(n: u64) -> Result<u32, ConfigError> {
    u32::try_from(n).map_err(|_| ConfigError::BadConfig)
}

fn to_i64(n: u64) -> Result<i64, ConfigError> {
    i64::try_from(n).map_err(|_| ConfigError::BadConfig)
}

fn float(v: &Value) -> Result<f64, ConfigError> {
    let text = number_text(v).map_err(|_| ConfigError::BadConfig)?;
    let n = text
        .parse::<f64>()
        .map_err(|_| ConfigError::BadConfig)?;
    if !n.is_finite() {
        return Err(ConfigError::BadConfig);
    }
    Ok(n)
}

fn list_ids(v: &Value) -> Result<Ids, ConfigError> {
    let arr = v.as_array().ok_or(ConfigError::BadConfig)?;
    let mut out = Ids::default();
    for x in arr {
        let n = int_as_u64(x)?;
        out.push(to_u32(n)?)?;
    }
    Ok(out)
}

fn list_rows(v: &Value) -> Result<List<u64, 8>, ConfigError> {
    let arr = v.as_array().ok_or(ConfigError::BadConfig)?;
    let mut out = List::<u64, 8>::default();
    for x in arr {
        let n = int_as_u64(x)?;
        out.push(n)?;
    }
    Ok(out)
}

/// rope_theta, compress_rope_theta and rope_scaling (or rope_parameters), as
/// RopeConfig.from_dict.
fn rope(text: &Map<String, Value>) -> Result<Rope, ConfigError> {
    let mut r = Rope::default();
    if let Some(v) = text.get("rope_theta") {
        r.theta = float(v)?;
    }
    if let Some(v) = text.get("compress_rope_theta") {
        r.compress_theta = float(v)?;
    }
    if let Some(v) = text.get("max_position_embeddings") {
        r.max_positions = int_as_u64(v)?;
    }
    let scaling = text.get("rope_scaling").or_else(|| text.get("rope_parameters"));
    r.factor = 1.0;
    r.original_max_positions = r.max_positions;
    r.yarn = false;
    if let Some(s) = scaling {
        if let Some(o) = s.as_object() {
            if let Some(v) = o.get("factor") {
                r.factor = float(v)?;
            }
            if let Some(v) = o.get("original_max_position_embeddings") {
                r.original_max_positions = int_as_u64(v)?;
            }
            if let Some(v) = o.get("beta_fast") {
                r.beta_fast = float(v)?;
            }
            if let Some(v) = o.get("beta_slow") {
                r.beta_slow = float(v)?;
            }
            let kind = o.get("rope_type").or_else(|| o.get("type"));
            r.yarn = match kind {
                Some(k) => k.as_str().is_some_and(|s| s != "default"),
                None => false,
            };
        }
    }
    Ok(r)
}

/// The checkpoint's storage format, its shapes not required: a backend's
/// small checkpoint admits it this way.
fn require_format(top: &Map<String, Value>) -> Result<Format, ConfigError> {
    let model = top.get("model_type").ok_or(ConfigError::MissingField)?;
    if model.as_str() != Some("deepseek_v41") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    let quant = top
        .get("quantization_config")
        .ok_or(ConfigError::MissingField)?;
    let quant = quant.as_object().ok_or(ConfigError::BadConfig)?;
    let method = quant.get("quant_method").ok_or(ConfigError::MissingField)?;
    let Some(method) = method.as_str() else {
        return Err(ConfigError::UnsupportedCheckpoint);
    };
    if method == "exl3" {
        checkpoint_metadata::require(&Value::Object(quant.clone()))?;
        return Ok(Format::Exl3);
    }
    if method == "fp8" {
        return require_release_fp8(quant);
    }
    Err(ConfigError::UnsupportedCheckpoint)
}

/// A full checkpoint: the storage format, then the release's metadata.
fn require_checkpoint(
    top: &Map<String, Value>,
    text: &Map<String, Value>,
) -> Result<Format, ConfigError> {
    let format = require_format(top)?;
    require_metadata(top, text)?;
    Ok(format)
}

fn require_metadata(top: &Map<String, Value>, text: &Map<String, Value>) -> Result<(), ConfigError> {
    let model = top.get("model_type").ok_or(ConfigError::MissingField)?;
    if model.as_str() != Some("deepseek_v41") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    for key in [
        "candidate_block_size",
        "candidate_source_layer_id",
        "candidate_topk_blocks",
        "compress_ratios",
        "compress_rope_theta",
        "engram_compressed_vocab_size",
        "engram_head_dim",
        "engram_layer_ids",
        "engram_max_ngram_size",
        "engram_n_heads",
        "engram_num_embeddings",
        "engram_pad_token_id",
        "engram_vocab_size",
        "hc_eps",
        "hc_mult",
        "hc_sinkhorn_iters",
        "head_dim",
        "hidden_size",
        "index_head_dim",
        "index_n_heads",
        "index_source_layer_ids",
        "index_topk",
        "kv_source_layer_ids",
        "max_position_embeddings",
        "moe_intermediate_size",
        "n_routed_experts",
        "n_shared_experts",
        "norm_topk_prob",
        "num_attention_heads",
        "num_experts_per_tok",
        "num_hidden_layers",
        "num_key_value_heads",
        "num_nextn_predict_layers",
        "o_groups",
        "o_lora_rank",
        "q_lora_rank",
        "qk_rope_head_dim",
        "rms_norm_eps",
        "rope_theta",
        "routed_scaling_factor",
        "scoring_func",
        "sliding_window",
        "swiglu_limit",
        "topk_method",
        "vocab_size",
    ] {
        if !text.contains_key(key) {
            return Err(ConfigError::MissingField);
        }
    }
    if to_u32(int_as_u64(text.get("num_key_value_heads").unwrap())?)? != 1 {
        return Err(ConfigError::UnsupportedArchitecture);
    }
    let r = text
        .get("rope_scaling")
        .ok_or(ConfigError::MissingField)?;
    let r = r.as_object().ok_or(ConfigError::BadConfig)?;
    for key in [
        "rope_type",
        "factor",
        "beta_fast",
        "beta_slow",
        "original_max_position_embeddings",
    ] {
        if !r.contains_key(key) {
            return Err(ConfigError::MissingField);
        }
    }
    if r.get("rope_type").and_then(Value::as_str) != Some("yarn") {
        return Err(ConfigError::UnsupportedArchitecture);
    }
    Ok(())
}

/// The release's own format: FP8 weights in 32x32 blocks with E8M0 scales,
/// the routed experts in MXFP4.
fn require_release_fp8(quant: &Map<String, Value>) -> Result<Format, ConfigError> {
    let block = quant
        .get("weight_block_size")
        .ok_or(ConfigError::UnsupportedCheckpoint)?;
    let block = block
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or(ConfigError::UnsupportedCheckpoint)?;
    for v in block {
        let n = unsigned::<u64>(v).map_err(|_| ConfigError::UnsupportedCheckpoint)?;
        if n != 32 {
            return Err(ConfigError::UnsupportedCheckpoint);
        }
    }
    if quant.get("scale_fmt").and_then(Value::as_str) != Some("ue8m0") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    if quant.get("expert_dtype").and_then(Value::as_str) != Some("fp4") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    Ok(Format::ReleaseFp8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fmt::Write as _;

    const FIXTURE_CONFIG: &str = include_str!("../fixtures/config.json");
    const FIXTURE_FLASH1017: &str = include_str!("../fixtures/flash1017-config.json");
    const FIXTURE_DSQ: &str = include_str!("../fixtures/flash1017-dsq-config.json");
    const DSQ_PUBLIC_VERSION: &str = "dsq-1 (exllamav3 1.5.4 quantize_exl3)";

    /// Mirrors `config.zig:414 test "config integers retain exact unsigned
    /// boundaries and integral notation"` (serde_json renders out-of-range
    /// JSON numbers as f64, so those cases pass the same numeric text as a
    /// JSON string).
    #[test]
    fn config_integers_retain_exact_unsigned_boundaries_and_integral_notation() {
        let num = |s: &str| serde_json::from_str::<Value>(s).expect("json number");
        assert_eq!(unsigned::<u32>(&num("4294967295")), Ok(u32::MAX));
        assert_eq!(
            unsigned::<u64>(&Value::String("18446744073709551615.0".into())),
            Ok(u64::MAX)
        );
        assert_eq!(unsigned::<u32>(&num("5.120e3")), Ok(5120));
        assert_eq!(unsigned::<u32>(&json!("5120")), Ok(5120));
        assert_eq!(unsigned::<u32>(&num("-0.0")), Ok(0));
        assert_eq!(
            unsigned::<u32>(&num("4294967296")),
            Err(NumberError::Overflow)
        );
        assert_eq!(
            unsigned::<u64>(&Value::String("18446744073709551616".into())),
            Err(NumberError::Overflow)
        );
        assert_eq!(
            unsigned::<u64>(&Value::String("18446744073709551616.0".into())),
            Err(NumberError::Overflow)
        );
        assert_eq!(
            unsigned::<u64>(&Value::String("18446744073709551615.1".into())),
            Err(NumberError::InvalidNumber)
        );
        assert_eq!(
            unsigned::<u32>(&Value::String("5120.0000000000000000001".into())),
            Err(NumberError::InvalidNumber)
        );
        assert_eq!(
            unsigned::<u32>(&Value::String("1e-100".into())),
            Err(NumberError::InvalidNumber)
        );
        assert_eq!(unsigned::<u32>(&num("-1.0")), Err(NumberError::Overflow));
        assert_eq!(
            unsigned::<u32>(&Value::String("1e100".into())),
            Err(NumberError::Overflow)
        );
    }

    /// Mirrors `config.zig:434 test "Engram pad alias cannot override the
    /// admitted token id"`.
    #[test]
    fn engram_pad_alias_cannot_override_the_admitted_token_id() {
        let bad = format!("{{\"engram_pad_id\":129280,{}", &FIXTURE_CONFIG[1..]);
        assert_eq!(Config::parse(&bad).err(), Some(ConfigError::BadConfig));
        let nested = FIXTURE_CONFIG.replace(
            "\"engram_pad_token_id\": 2",
            "\"engram_pad_token_id\": 2, \"engram_pad_id\": 129280",
        );
        assert_eq!(
            Config::parse(&nested).err(),
            Some(ConfigError::BadConfig)
        );
        let conflict = format!("{{\"engram_pad_id\":3,{}", &FIXTURE_CONFIG[1..]);
        assert_eq!(
            Config::parse(&conflict).err(),
            Some(ConfigError::BadConfig)
        );
    }

    /// Mirrors `config.zig:448 test "asset metadata preserves release checks,
    /// and the release's own config parses as its FP8 format"`.
    #[test]
    fn asset_metadata_preserves_release_checks_and_release_config_parses_as_its_fp8_format() {
        let c = Config::parse_metadata(FIXTURE_FLASH1017).expect("metadata parse");
        assert_eq!(c.engram_compressed_vocab, 99092);
        assert_eq!(c.hidden, 5120);
        // the release's own config parses for the backends that run it; the
        // metadata path stays the asset generator's
        let full = Config::parse(FIXTURE_FLASH1017).expect("full parse");
        assert_eq!(full.format, Format::ReleaseFp8);
        let missing = FIXTURE_FLASH1017.replace("engram_n_heads", "unused_engram_heads");
        assert_eq!(
            Config::parse_metadata(&missing).err(),
            Some(ConfigError::MissingField)
        );
        let changed = FIXTURE_FLASH1017.replace("5120", "5248");
        assert_eq!(
            Config::parse_metadata(&changed).err(),
            Some(ConfigError::UnsupportedArchitecture)
        );
    }

    /// Mirrors `format_test.zig:49 test "an EXL3 config still parses and names
    /// the EXL3 format"`.
    #[test]
    fn an_exl3_config_still_parses_and_names_the_exl3_format() {
        let c = Config::parse(FIXTURE_CONFIG).expect("exl3 parse");
        assert_eq!(c.format, Format::Exl3);
    }

    const RELEASE_QUANT: &str = "\"quantization_config\": {\n  \"quant_method\": \"fp8\",\n  \"activation_scheme\": \"dynamic\",\n  \"weight_block_size\": [32, 32],\n  \"scale_fmt\": \"ue8m0\",\n  \"expert_dtype\": \"fp4\"\n}";

    /// The fixture's quantization_config, from its first quote to its last
    /// brace (`format_test.zig:29 quant_span`).
    fn quant_span(text: &str) -> (usize, usize) {
        let key = "\"quantization_config\"";
        let start = text.find(key).expect("quantization_config");
        let open = start + text[start..].find('{').expect("open brace");
        let mut depth = 0usize;
        for (i, ch) in text.char_indices().skip_while(|&(i, _)| i < open) {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return (start, i + 1);
                    }
                }
                _ => {}
            }
        }
        unreachable!("balanced quantization_config")
    }

    /// The release's config: the fixture's text_config with the release's own
    /// quantization_config (`format_test.zig:40 releaseConfig`).
    fn release_config() -> String {
        let (start, end) = quant_span(FIXTURE_CONFIG);
        format!(
            "{}{}{}",
            &FIXTURE_CONFIG[..start],
            RELEASE_QUANT,
            &FIXTURE_CONFIG[end..]
        )
    }

    /// Mirrors `format_test.zig:56 test "the release's own config parses and
    /// names the release format"`.
    #[test]
    fn the_release_own_config_parses_and_names_the_release_format() {
        let json = release_config();
        let c = Config::parse(&json).expect("release parse");
        assert_eq!(c.format, Format::ReleaseFp8);
        // the release's text_config is the admitted one, key for key
        assert_eq!(c.hidden, 5120);
        assert_eq!(c.layers, 40);
    }

    /// Mirrors `format_test.zig:67 test "a release config with 128x128 blocks,
    /// a wrong scale format or a wrong expert dtype is refused"`.
    #[test]
    fn a_release_config_with_128x128_blocks_wrong_scale_or_wrong_expert_is_refused() {
        let json = release_config();
        let bad_block = json.replace("[32, 32]", "[128, 128]");
        assert_eq!(
            Config::parse(&bad_block).err(),
            Some(ConfigError::UnsupportedCheckpoint)
        );
        let bad_scale = json.replace("\"ue8m0\"", "\"mxfp8\"");
        assert_eq!(
            Config::parse(&bad_scale).err(),
            Some(ConfigError::UnsupportedCheckpoint)
        );
        let bad_expert = json.replace("\"expert_dtype\": \"fp4\"", "\"expert_dtype\": \"fp8\"");
        assert_eq!(
            Config::parse(&bad_expert).err(),
            Some(ConfigError::UnsupportedCheckpoint)
        );
        let bad_method = json.replace("\"quant_method\": \"fp8\"", "\"quant_method\": \"int8\"");
        assert_eq!(
            Config::parse(&bad_method).err(),
            Some(ConfigError::UnsupportedCheckpoint)
        );
    }

    /// Mirrors `host_test.zig:12 test "the release config.json: topology,
    /// routing and rope"`.
    #[test]
    fn the_release_config_json_topology_routing_and_rope() {
        let c = Config::parse(FIXTURE_CONFIG).expect("release config");
        assert_eq!(c.vocab, 129280);
        assert_eq!(c.all_layers(), 43);
        assert_eq!(c.eps, 1e-20);
        assert!(c.rope.yarn && c.rope.factor == 16.0 && c.rope.original_max_positions == 65536);
        assert_eq!(c.rope.compress_theta, 160000.0);
        assert_eq!(c.mode(1), Mode::Swa);
        assert_eq!(c.mode(2), Mode::Full);
        assert_eq!(c.mode(3), Mode::Reuse);
        assert_eq!(c.mode(20), Mode::Full);
        assert_eq!(c.mode(24), Mode::Reindex);
        assert_eq!(c.mode(41), Mode::Swa);
        assert_eq!(c.kv_source(19), Some(14));
        assert_eq!(c.kv_source(39), Some(20));
        assert_eq!(c.index_source(39), Some(36));
        assert!(c.is_candidate_source(20) && c.uses_candidates(24) && !c.uses_candidates(20));
        assert_eq!(c.experts_of(40), (128, 3));
        assert_eq!(c.hash_cols(), 24);
        assert!(c.is_engram(14) && !c.is_engram(2));
        assert_eq!(c.eos, 1);
        // the release's values equal the Config defaults
        let d = Config::default();
        assert_eq!(d.compress_ratios.items(), c.compress_ratios.items());
        assert_eq!(d.engram_rows.items(), c.engram_rows.items());
        assert_eq!(
            Config::parse("{\"scoring_func\": \"sigmoid\"}").err(),
            Some(ConfigError::UnsupportedScoring)
        );
        assert_eq!(
            Config::parse("{\"compress_ratios\": [0, 3]}").err(),
            Some(ConfigError::BadConfig)
        );
        Config::tiny().validate().expect("tiny config validates");
    }

    /// Mirrors `dsq_admission_test.zig:17 test "dsq admission: exact public
    /// config passes the serving Config.read path on CPU"`.
    #[test]
    fn dsq_admission_exact_public_config_passes_the_serving_read_path_on_cpu() {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(FIXTURE_DSQ.as_bytes());
        let mut hex = String::new();
        for byte in digest {
            write!(&mut hex, "{byte:02x}").expect("hex write");
        }
        assert_eq!(
            hex,
            "8716a12d34f798e991bcc8e6689b25c006dd8a9675de5653e685094503c5d864"
        );
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-config-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(dir.join("config.json"), FIXTURE_DSQ).expect("write config");
        let admitted = Config::read(&dir).expect("Config::read");
        std::fs::remove_dir_all(&dir).expect("cleanup temp dir");
        let metadata = Config::parse_metadata(FIXTURE_DSQ).expect("metadata");
        assert_eq!(admitted.hidden, 5120);
        assert_eq!(admitted.experts, 384);
        assert_eq!(
            metadata.engram_compressed_vocab,
            admitted.engram_compressed_vocab
        );
        assert_eq!(metadata.engram_rows.items(), admitted.engram_rows.items());
        admitted.validate_release().expect("release validates");
    }

    /// Mirrors `dsq_admission_test.zig:35 test "dsq admission: format identity
    /// is independent of producer version and pack annotations"`.
    #[test]
    fn dsq_admission_format_identity_is_independent_of_producer_version_and_annotations() {
        for version in [
            "dsq-1",
            "dsq-1 (other-exporter 9.0)",
            "1",
            "1.4.2",
            "1.future",
        ] {
            let changed = FIXTURE_DSQ.replace(DSQ_PUBLIC_VERSION, version);
            Config::parse(&changed).unwrap_or_else(|e| panic!("version {version}: {e}"));
        }
        for codebook in ["inst3", "mcg", "mul1"] {
            let field = format!("\"codebook\": \"{codebook}\"");
            let changed = FIXTURE_DSQ.replace("\"codebook\": \"mul1\"", &field);
            Config::parse(&changed).unwrap_or_else(|e| panic!("codebook {codebook}: {e}"));
        }
    }

    fn refusal(expected: ConfigError, before: &str, after: &str) {
        let changed = FIXTURE_DSQ.replace(before, after);
        assert_ne!(FIXTURE_DSQ, changed, "replacement changed nothing: {before}");
        assert_eq!(
            Config::parse(&changed).err(),
            Some(expected),
            "{before} -> {after}"
        );
    }

    /// Mirrors `dsq_admission_test.zig:50 test "dsq admission: unknown or
    /// malformed metadata and release geometry remain refused"`.
    #[test]
    fn dsq_admission_unknown_or_malformed_metadata_and_release_geometry_remain_refused() {
        for version in [
            "dsq-2",
            "dsq-10",
            "dsq-1broken",
            "dsq-1 ()",
            "dsq-1 (producer",
            "2.0",
        ] {
            refusal(
                ConfigError::UnsupportedCheckpoint,
                DSQ_PUBLIC_VERSION,
                version,
            );
        }
        refusal(
            ConfigError::UnsupportedCheckpoint,
            "\"quant_method\": \"exl3\"",
            "\"quant_method\": \"fp8\"",
        );
        refusal(
            ConfigError::UnsupportedCheckpoint,
            "\"quant_method\": \"exl3\"",
            "\"quant_method\": false",
        );
        refusal(
            ConfigError::MissingField,
            "\"quant_method\":",
            "\"missing_quant_method\":",
        );
        refusal(
            ConfigError::UnsupportedCheckpoint,
            &format!("\"version\": \"{DSQ_PUBLIC_VERSION}\""),
            "\"version\": 1",
        );
        refusal(
            ConfigError::BadConfig,
            "\"quantization_config\": {",
            "\"quantization_config\": null, \"ignored_quant\": {",
        );
        refusal(
            ConfigError::MissingField,
            "\"version\":",
            "\"missing_version\":",
        );
        refusal(
            ConfigError::MissingField,
            "\"codebook\":",
            "\"missing_codebook\":",
        );
        refusal(
            ConfigError::UnsupportedCheckpoint,
            "\"codebook\": \"mul1\"",
            "\"codebook\": \"unknown\"",
        );
        refusal(
            ConfigError::UnsupportedCheckpoint,
            "\"out_scales\": \"always\"",
            "\"out_scales\": \"unknown\"",
        );
        refusal(
            ConfigError::MissingField,
            "\"out_scales\":",
            "\"missing_out_scales\":",
        );
        refusal(
            ConfigError::MissingField,
            "\"index_topk\":",
            "\"missing_index_topk\":",
        );
        refusal(
            ConfigError::UnsupportedArchitecture,
            "\"hidden_size\": 5120",
            "\"hidden_size\": 5248",
        );
        refusal(
            ConfigError::UnsupportedArchitecture,
            "\"num_key_value_heads\": 1",
            "\"num_key_value_heads\": 2",
        );
        refusal(
            ConfigError::UnsupportedCheckpoint,
            "\"model_type\": \"deepseek_v41\"",
            "\"model_type\": \"other\"",
        );
    }

    /// Mirrors `dsq_admission_test.zig:72 test "dsq admission: legacy 1.x
    /// optional metadata remains backward compatible"`.
    #[test]
    fn dsq_admission_legacy_1x_optional_metadata_remains_backward_compatible() {
        let legacy = FIXTURE_DSQ.replace(DSQ_PUBLIC_VERSION, "1.4.2");
        let without_codebook = legacy.replace("\"codebook\":", "\"unused_codebook\":");
        let without_scales = without_codebook.replace("\"out_scales\":", "\"unused_out_scales\":");
        Config::parse(&without_scales).expect("legacy metadata parses");
    }

    /// Port-added: `parseShapes` admits the release's format without its
    /// release geometry checks, and a missing file is a bad config.
    #[test]
    fn port_added_parse_shapes_admits_small_checkpoints_and_missing_file_is_bad_config() {
        let c = Config::parse_shapes(FIXTURE_FLASH1017).expect("shapes parse");
        assert_eq!(c.format, Format::ReleaseFp8);
        assert_eq!(c.hidden, 5120);
        let missing_dir = std::env::temp_dir().join(format!(
            "tensorfold-dsv41-missing-{}",
            std::process::id()
        ));
        assert_eq!(
            Config::read(&missing_dir).err(),
            Some(ConfigError::BadConfig)
        );
    }

    /// Port-added: release validation separates architecture scalars from
    /// cache layout lists and the YaRN rope capability.
    #[test]
    fn port_added_validate_release_categories() {
        let mut c = Config::default();
        c.validate_release().expect("default is the release");
        c.hidden = 5248;
        assert_eq!(
            c.validate_release().err(),
            Some(ConfigError::UnsupportedArchitecture)
        );
        let c = Config {
            dspark_targets: Ids::of(&[37, 38]),
            ..Config::default()
        };
        assert_eq!(
            c.validate_release().err(),
            Some(ConfigError::UnsupportedCacheLayout)
        );
        let c = Config {
            engram_layers: Ids::of(&[1]),
            engram_rows: List::of(&[384_006_168]),
            ..Config::default()
        };
        assert_eq!(
            c.validate_release().err(),
            Some(ConfigError::UnsupportedCacheLayout)
        );
        let c = Config {
            rope: Rope {
                yarn: false,
                ..Rope::default()
            },
            ..Config::default()
        };
        assert_eq!(
            c.validate_release().err(),
            Some(ConfigError::UnsupportedArchitecture)
        );
        let c = Config {
            rope: Rope {
                theta: 1.0,
                ..Rope::default()
            },
            ..Config::default()
        };
        assert_eq!(
            c.validate_release().err(),
            Some(ConfigError::UnsupportedArchitecture)
        );
    }
}
