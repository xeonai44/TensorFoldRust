//! Llama (model_type llama) admission: dense GQA, 128-wide heads, default RoPE; `qualified` checkpoints only.
//!
//! Port of `zig/src/families/llama/config.zig`'s declarations, qualified
//! table, geometry helpers and inverse frequencies (the serde-free half; the
//! JSON parse belongs to a later JSON-enabled slice).

pub const HEAD_DIM: usize = 128;
pub const MAX_LAYERS: usize = 128;
pub const MAX_EOS: usize = 4;
/// Query heads a key head at most: a decode attention threadgroup holds a simdgroup each.
pub const MAX_GROUP: usize = 32;
pub const INT4_GROUP: usize = 32;

/// What a qualified checkpoint was checked for: served on its own, or drafting for a served one.
///
/// Upstream: `config.zig:16  pub const Role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Served,
    Drafter,
}

/// The projections' storage: bf16, compressed-tensors int4 g32, or TFQ5.
///
/// Upstream: `config.zig:19  pub const Weights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Bf16,
    Int4G32,
    Tfq5,
}

/// Smooth Llama-3 RoPE scaling parameters (HF `rope_type: "llama3"`).
///
/// Upstream: `config.zig:22  pub const Llama3Rope`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3Rope {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

/// A checkpoint checked on the device, by the geometry and weights its config names.
///
/// Upstream: `config.zig:39  pub const Qualified`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qualified {
    pub name: &'static str,
    pub role: Role,
    pub weights: Weights,
    /// served with --drafter: its drafts were measured to pay on the device; otherwise refused by name
    pub drafted: bool,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub theta: f64,
    pub context: usize,
}

/// Upstream: `config.zig:29  pub const tfq5_qualified`.
pub const TFQ5_QUALIFIED: Qualified = Qualified {
    name: "TFQ5-Dense",
    role: Role::Served,
    weights: Weights::Tfq5,
    drafted: false,
    hidden: 0,
    intermediate: 0,
    layers: 0,
    heads: 0,
    kv_heads: 0,
    vocab: 0,
    theta: 0.0,
    context: 0,
};

/// The checkpoints the family serves; another `llama` checkpoint is refused until it has been checked the same way.
///
/// Upstream: `config.zig:58  pub const qualified`.
pub static QUALIFIED: [Qualified; 3] = [
    Qualified {
        name: "Nanbeige4.3-33B",
        role: Role::Served,
        weights: Weights::Bf16,
        drafted: true,
        hidden: 7168,
        intermediate: 22016,
        layers: 52,
        heads: 56,
        kv_heads: 8,
        vocab: 166912,
        theta: 120000000.0,
        context: 524288,
    },
    Qualified {
        name: "Nanbeige4.3-33B-INT4",
        role: Role::Served,
        weights: Weights::Int4G32,
        drafted: false,
        hidden: 7168,
        intermediate: 22016,
        layers: 52,
        heads: 56,
        kv_heads: 8,
        vocab: 166912,
        theta: 120000000.0,
        context: 524288,
    },
    Qualified {
        name: "Nanbeige4.1-3B",
        role: Role::Drafter,
        weights: Weights::Bf16,
        drafted: false,
        hidden: 2560,
        intermediate: 10496,
        layers: 32,
        heads: 20,
        kv_heads: 4,
        vocab: 166144,
        theta: 70000000.0,
        context: 262144,
    },
];

/// Attention's score scale, 1 / sqrt(head_dim).
///
/// Upstream: `config.zig:71  pub fn headScale`.
#[must_use]
pub fn head_scale() -> f32 {
    1.0 / (HEAD_DIM as f32).sqrt()
}

/// Why a config refused (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadLlamaConfig,
    BadLlamaContext,
    BadLlamaEos,
    UnsupportedLlamaGeometry,
    UnsupportedLlamaRotary,
    UnsupportedLlamaPrecision,
    UnqualifiedLlamaCheckpoint,
}

impl ConfigError {
    pub fn name(self) -> &'static str {
        match self {
            ConfigError::BadLlamaConfig => "BadLlamaConfig",
            ConfigError::BadLlamaContext => "BadLlamaContext",
            ConfigError::BadLlamaEos => "BadLlamaEos",
            ConfigError::UnsupportedLlamaGeometry => "UnsupportedLlamaGeometry",
            ConfigError::UnsupportedLlamaRotary => "UnsupportedLlamaRotary",
            ConfigError::UnsupportedLlamaPrecision => "UnsupportedLlamaPrecision",
            ConfigError::UnqualifiedLlamaCheckpoint => "UnqualifiedLlamaCheckpoint",
        }
    }
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
impl std::error::Error for ConfigError {}

/// Upstream: `config.zig:76  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub context: usize,
    pub weights: Weights,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub llama3_rope: Option<Llama3Rope>,
    pub eos: [u32; MAX_EOS],
    pub eos_count: usize,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            hidden: 7168,
            intermediate: 22016,
            layers: 52,
            heads: 56,
            kv_heads: 8,
            vocab: 166912,
            eps: 1e-5,
            theta: 120000000.0,
            context: 524288,
            weights: Weights::Bf16,
            tie_word_embeddings: false,
            attention_bias: false,
            llama3_rope: None,
            eos: [0; MAX_EOS],
            eos_count: 0,
        }
    }
}

impl Config {
    /// The qualified checkpoint this config names.
    ///
    /// Upstream: `config.zig:98  pub fn qualification`.
    ///
    /// # Errors
    /// [`ConfigError::UnqualifiedLlamaCheckpoint`].
    pub fn qualification(&self) -> Result<&'static Qualified, ConfigError> {
        if self.weights == Weights::Tfq5 {
            return Ok(&TFQ5_QUALIFIED);
        }
        for q in &QUALIFIED {
            if self.weights == q.weights
                && self.hidden == q.hidden
                && self.intermediate == q.intermediate
                && self.layers == q.layers
                && self.heads == q.heads
                && self.kv_heads == q.kv_heads
                && self.vocab == q.vocab
                && self.theta == q.theta
                && self.context == q.context
            {
                return Ok(q);
            }
        }
        Err(ConfigError::UnqualifiedLlamaCheckpoint)
    }

    pub fn query_width(&self) -> usize {
        self.heads * HEAD_DIM
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    pub fn qkv_width(&self) -> usize {
        self.query_width() + 2 * self.kv_width()
    }

    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }

    pub fn scale(&self) -> f32 {
        head_scale()
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    /// RoPE inverse frequencies [head_dim / 2] as fp32: HF's 1 / theta^(2i / head_dim), plus optional llama3 scaling.
    ///
    /// Upstream: `config.zig:134  pub fn inverseFrequencies`.
    pub fn inverse_frequencies(&self, out: &mut [f32]) {
        for (i, f) in out.iter_mut().enumerate() {
            let e = (2 * i) as f64 / HEAD_DIM as f64;
            let inv_freq = 1.0 / self.theta.powf(e);
            if let Some(r) = self.llama3_rope {
                let wavelen = 2.0 * std::f64::consts::PI / inv_freq;
                let high_wavelen = r.original_max_position_embeddings / r.high_freq_factor;
                let low_wavelen = r.original_max_position_embeddings / r.low_freq_factor;
                *f = if wavelen < high_wavelen {
                    inv_freq as f32
                } else if wavelen > low_wavelen {
                    (inv_freq / r.factor) as f32
                } else {
                    let smooth = (r.original_max_position_embeddings / wavelen - r.low_freq_factor)
                        / (r.high_freq_factor - r.low_freq_factor);
                    ((1.0 - smooth) * inv_freq / r.factor + smooth * inv_freq) as f32
                };
            } else {
                *f = inv_freq as f32;
            }
        }
    }
}
