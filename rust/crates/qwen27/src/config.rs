//! Qwen3.5-class text shapes (dense or routed), layer schedule, rotary
//! metadata, ordered checkpoint EOS ids and host rank shard arithmetic.
//!
//! Port of `zig/src/families/qwen27/config.zig` (461 lines): the dense and
//! routed text config, the looped SenseNova-Loop plan fields (delegating the
//! loop settings to the ported `tensorfold-sensenova` config), the tied-head
//! switch, the embedding bound and the rank `split`/`Shard` arithmetic.

use serde_json::{Map, Value};
use tensorfold_core::{qwen35_layers, qwen35_rules};

/// The layer kinds (upstream config.zig:5  Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Linear,
    Attention,
}

pub const MAX_LAYERS: usize = 128;
pub const MAX_EOS: usize = 8;
pub const MAX_MHC_ITERATIONS: u32 = 1000;

/// Why a config refused (upstream's error set over config.zig).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotQwenDense,
    TiedEmbeddingHead,
    BadTiedHead,
    UnsupportedAttentionGate,
    UnsupportedActivation,
    UnsupportedStateType,
    UnsupportedMrope,
    UnsupportedLayer,
    BadLayerTypes,
    UnsupportedLayerTypes,
    BadFullAttentionInterval,
    LayerTypesContradictFullAttentionInterval,
    UnsupportedRopeScaling,
    RopeYarnFactor,
    RopeYarnConflict,
    UnsupportedRouting,
    UnsupportedSenseNovaMhc,
    InvalidConfig,
    UnsupportedModel,
    MissingField,
    BadLoopSettings,
    BadMhcConfig,
    MhcCrossesLoopBoundary,
    MissingFullAttention,
    BadRopeConfig,
    MaxPositionExceedsCeiling,
    InvalidLoopCount,
    TooManyExecutionSteps,
    BadEos,
    TooManyEos,
    MissingEos,
    BadShard,
    BadEmbedding,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadConfig => "bad config",
            Error::NotQwenDense => "the model is not a dense Qwen text model",
            Error::TiedEmbeddingHead => "tied embedding heads are unsupported",
            Error::BadTiedHead => "BadTiedHead",
            Error::UnsupportedAttentionGate => "the attention gate is unsupported",
            Error::UnsupportedActivation => "the activation contract is unsupported",
            Error::UnsupportedStateType => "the linear attention state type is unsupported",
            Error::UnsupportedMrope => "only interleaved mrope is supported",
            Error::UnsupportedLayer => "an unsupported layer type",
            Error::BadLayerTypes => "BadLayerTypes",
            Error::UnsupportedLayerTypes => "UnsupportedLayerTypes",
            Error::BadFullAttentionInterval => "BadFullAttentionInterval",
            Error::LayerTypesContradictFullAttentionInterval => {
                "LayerTypesContradictFullAttentionInterval"
            }
            Error::UnsupportedRopeScaling => "UnsupportedRopeScaling",
            Error::RopeYarnFactor => "RopeYarnFactor",
            Error::RopeYarnConflict => "RopeYarnConflict",
            Error::UnsupportedRouting => "UnsupportedRouting",
            Error::UnsupportedSenseNovaMhc => "UnsupportedSenseNovaMhc",
            Error::InvalidConfig => "InvalidConfig",
            Error::UnsupportedModel => "UnsupportedModel",
            Error::MissingField => "MissingField",
            Error::BadLoopSettings => "BadLoopSettings",
            Error::BadMhcConfig => "BadMhcConfig",
            Error::MhcCrossesLoopBoundary => "MhcCrossesLoopBoundary",
            Error::MissingFullAttention => "MissingFullAttention",
            Error::BadRopeConfig => "BadRopeConfig",
            Error::MaxPositionExceedsCeiling => "MaxPositionExceedsCeiling",
            Error::InvalidLoopCount => "InvalidLoopCount",
            Error::TooManyExecutionSteps => "TooManyExecutionSteps",
            Error::BadEos => "an EOS id past the vocabulary",
            Error::TooManyEos => "too many EOS ids",
            Error::MissingEos => "no EOS id",
            Error::BadShard => "BadShard",
            Error::BadEmbedding => "BadEmbedding",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The text config (upstream config.zig:9  Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_kernel: usize,
    pub eps: f32,
    pub rope_dims: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub kinds: Vec<Kind>,
    pub eos: Vec<u32>,
    pub max_position: usize,
    pub mrope_interleaved: bool,
    /// Tensor-parallel rank and world (one Mac: 0/1).
    pub rank: u32,
    pub ranks: u32,
    pub split_attention: bool,
    pub looped: bool,
    /// Physical layers of a looped model (0: `layers`).
    pub physical_layers: usize,
    /// Physical layer each execution step runs.
    pub exec_phys: Vec<usize>,
    /// Routed experts (MoE), their picks and width; 0: dense MLP.
    pub experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub renorm: bool,
    /// The head is the embedding.
    pub tied_head: bool,
}

impl Default for Config {
    /// The 27B defaults (upstream config.zig's fields have no defaults; the
    /// GDN contract tests construct the target's own shape — the port names
    /// the construction).
    fn default() -> Config {
        Config {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: 248320,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            k_heads: 16,
            v_heads: 48,
            dk: 128,
            dv: 128,
            conv_kernel: 4,
            eps: 1e-6,
            rope_dims: 64,
            rope_theta: 1e7,
            mrope_section: [11, 11, 10],
            kinds: vec![Kind::Linear; MAX_LAYERS],
            eos: Vec::new(),
            max_position: 262_144,
            mrope_interleaved: true,
            rank: 0,
            ranks: 1,
            split_attention: false,
            looped: false,
            physical_layers: 0,
            exec_phys: (0..MAX_LAYERS).collect(),
            experts: 0,
            top_k: 0,
            moe_intermediate: 0,
            renorm: false,
            tied_head: false,
        }
    }
}

impl Config {
    /// The target's own defaults with the dims overridden (the GDN tests'
    /// construction).
    #[allow(clippy::too_many_arguments)]
    pub fn default_with(
        hidden: usize,
        intermediate: usize,
        layers: usize,
        vocab: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        k_heads: usize,
        v_heads: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
    ) -> Config {
        Config {
            hidden,
            intermediate,
            layers,
            vocab,
            heads,
            kv_heads,
            head_dim,
            k_heads,
            v_heads,
            dk,
            dv,
            conv_kernel,
            ..Default::default()
        }
    }

    /// Physical layers (`physical_layers` when set, else `layers`).
    pub fn physical_layers(&self) -> usize {
        if self.physical_layers != 0 {
            self.physical_layers
        } else {
            self.layers
        }
    }

    /// The kind of physical layer `phys` (upstream config.zig:78  physKind).
    pub fn phys_kind(&self, phys: usize) -> Kind {
        for exec in 0..self.layers {
            if self.exec_phys[exec] == phys {
                return self.kinds[exec];
            }
        }
        self.kinds[phys]
    }

    /// Whether experts are routed (upstream config.zig:83  moe).
    pub fn moe(&self) -> bool {
        self.experts != 0
    }

    pub fn kind(&self, layer: usize) -> Kind {
        self.kinds[layer]
    }

    /// 2 * heads * head_dim (upstream config.zig:34  qDim).
    pub fn q_dim(&self) -> usize {
        2 * self.heads * self.head_dim
    }

    /// kv_heads * head_dim (upstream config.zig:37  kvDim).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// v_heads * dv (upstream config.zig:40  gdnValueDim).
    pub fn gdn_value_dim(&self) -> usize {
        self.v_heads * self.dv
    }

    /// 2 * k_heads * dk + v_heads * dv (upstream config.zig:43  gdnQkvDim).
    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.k_heads * self.dk + self.gdn_value_dim()
    }

    /// This rank's first value head (upstream config.zig:114  valueHead0).
    pub fn value_head0(&self) -> usize {
        if self.split_attention {
            self.rank as usize * self.v_heads
        } else {
            0
        }
    }

    fn zba_heads(&self) -> usize {
        if self.split_attention {
            self.ranks as usize * self.v_heads
        } else {
            self.v_heads
        }
    }

    /// The rank's `b` row inside the fused `zba` row.
    pub fn zba_b(&self) -> usize {
        self.gdn_value_dim() + self.value_head0()
    }

    /// The rank's `a` row inside the fused `zba` row, after the `b` block.
    pub fn zba_a(&self) -> usize {
        self.gdn_value_dim() + self.zba_heads() + self.value_head0()
    }

    /// The fused `zba` row's width.
    pub fn zba_dim(&self) -> usize {
        self.gdn_value_dim() + 2 * self.zba_heads()
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }
}

/// A rank's slice of one tensor: elements `[from, from+len)` of the
/// checkpoint's rows, or of an input row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub from: usize,
    pub len: usize,
}

impl Span {
    pub fn end(self) -> usize {
        self.from + self.len
    }
}

/// A rank's share of the 27B: the checkpoint holds `global`'s shapes, `local`
/// is what this rank runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Shard {
    pub rank: u32,
    pub ranks: u32,
    pub global: Config,
    pub local: Config,
}

impl Shard {
    /// This rank's first output row in a module whose `local` rows each rank
    /// takes a block of.
    pub fn row0(&self, local: usize) -> usize {
        self.rank as usize * local
    }

    /// This rank's rows of a global-row module: local rows on a split
    /// dimension, the whole tensor on a replicated one.
    fn rows(&self, global: usize, local: usize) -> Span {
        if local == global {
            Span {
                from: 0,
                len: global,
            }
        } else {
            Span {
                from: self.row0(local),
                len: local,
            }
        }
    }

    pub fn splits_attention(&self) -> bool {
        self.local.split_attention
    }

    pub fn q_rows(&self) -> Span {
        self.rows(self.global.q_dim(), self.local.q_dim())
    }

    pub fn kv_rows(&self) -> Span {
        self.rows(self.global.kv_dim(), self.local.kv_dim())
    }

    pub fn qkv_spans(&self) -> [Span; 3] {
        let gqk = self.global.k_heads * self.global.dk;
        let q = self.rows(gqk, self.local.k_heads * self.local.dk);
        let k = self.rows(gqk, self.local.k_heads * self.local.dk);
        let v = self.rows(self.global.gdn_value_dim(), self.local.gdn_value_dim());
        [
            q,
            Span {
                from: gqk + k.from,
                len: k.len,
            },
            Span {
                from: 2 * gqk + v.from,
                len: v.len,
            },
        ]
    }

    pub fn conv_spans(&self) -> [Span; 3] {
        self.qkv_spans()
    }

    pub fn z_rows(&self) -> Span {
        self.rows(self.global.gdn_value_dim(), self.local.gdn_value_dim())
    }

    pub fn ab_rows(&self) -> Span {
        Span {
            from: 0,
            len: self.global.v_heads,
        }
    }

    pub fn value_rows(&self) -> Span {
        self.rows(self.global.v_heads, self.local.v_heads)
    }

    pub fn intermediate_rows(&self) -> Span {
        self.rows(self.global.intermediate, self.local.intermediate)
    }

    pub fn vocab_rows(&self) -> Span {
        self.rows(self.global.vocab, self.local.vocab)
    }

    pub fn output_rows(&self) -> Span {
        if self.splits_attention() {
            self.rows(self.global.hidden, self.global.hidden / self.ranks as usize)
        } else {
            Span {
                from: 0,
                len: self.global.hidden,
            }
        }
    }
}

/// Mode: full halves attention, linear attention and MLP; mlp splits only the
/// MLP and head, so one seam a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Full,
    Mlp,
}

/// Split the even dimensions: heads, GQA groups, GDN heads, MLP width and
/// vocabulary; embeddings and norms stay whole.
///
/// Upstream: `config.zig:230  pub fn split`.
pub fn split(c: &Config, rank: u32, ranks: u32, mode: Mode) -> Result<Shard, Error> {
    if !(2..=8).contains(&ranks) || rank >= ranks {
        return Err(Error::BadShard);
    }
    // routed experts and looped mHC run on one Mac only: no rank split is qualified
    if c.moe() || c.looped {
        return Err(Error::BadShard);
    }
    let ranks_usize = ranks as usize;
    if c.intermediate % ranks_usize != 0 || c.vocab % ranks_usize != 0 {
        return Err(Error::BadShard);
    }
    if mode == Mode::Full
        && (c.heads % ranks_usize != 0
            || c.kv_heads % ranks_usize != 0
            || c.k_heads % ranks_usize != 0
            || c.v_heads % ranks_usize != 0
            || c.hidden % ranks_usize != 0)
    {
        return Err(Error::BadShard);
    }
    let global = c.clone();
    let mut local = c.clone();
    if mode == Mode::Full {
        local.heads /= ranks_usize;
        local.kv_heads /= ranks_usize;
        local.k_heads /= ranks_usize;
        local.v_heads /= ranks_usize;
    }
    local.intermediate /= ranks_usize;
    local.vocab /= ranks_usize;
    local.rank = rank;
    local.ranks = ranks;
    local.split_attention = mode == Mode::Full;
    if local.heads == 0 || local.kv_heads == 0 || local.k_heads == 0 || local.v_heads == 0 {
        return Err(Error::BadShard);
    }
    if local.heads % local.kv_heads != 0 || local.v_heads % local.k_heads != 0 {
        return Err(Error::BadShard);
    }
    if local.heads / local.kv_heads != global.heads / global.kv_heads {
        return Err(Error::BadShard);
    }
    if local.q_dim() % 4 != 0
        || local.kv_dim() % 4 != 0
        || local.gdn_qkv_dim() % 4 != 0
        || local.gdn_value_dim() % 4 != 0
    {
        return Err(Error::BadShard);
    }
    if local.vocab % 4 != 0 || local.intermediate % 4 != 0 {
        return Err(Error::BadShard);
    }
    if local.layers != global.layers {
        return Err(Error::BadShard);
    }
    shape_products(&local)?;
    Ok(Shard {
        rank,
        ranks,
        global,
        local,
    })
}

/// The embedding table stays whole on every rank, so its gather bound is the
/// table's rows, not a shard's width.
///
/// Upstream: `config.zig:454  pub fn embedBound`.
pub fn embed_bound(c: &Config, rows: u64) -> Result<u32, Error> {
    if rows < c.vocab as u64 {
        return Err(Error::BadEmbedding);
    }
    u32::try_from(rows).map_err(|_| Error::BadEmbedding)
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadConfig)
}

/// The object view the affine block rides (upstream reuses config.object).
pub fn object_of(v: &Value) -> Result<&Map<String, Value>, Error> {
    object(v)
}

fn integer(v: &Value, zero: bool) -> Result<usize, Error> {
    let Some(i) = v.as_i64() else {
        return Err(Error::BadConfig);
    };
    if i < 0 || (!zero && i == 0) || i > u32::MAX as i64 {
        return Err(Error::BadConfig);
    }
    Ok(i as usize)
}

fn required(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    integer(o.get(key).ok_or(Error::BadConfig)?, false)
}

fn number(v: &Value) -> Result<f64, Error> {
    let n = if let Some(i) = v.as_i64() {
        i as f64
    } else if let Some(f) = v.as_f64() {
        f
    } else {
        return Err(Error::BadConfig);
    };
    if n.is_finite() {
        Ok(n)
    } else {
        Err(Error::BadConfig)
    }
}

fn optional(o: &Map<String, Value>, key: &str, fallback: f64) -> Result<f64, Error> {
    let Some(v) = o.get(key) else {
        return Ok(fallback);
    };
    if v.is_null() {
        return Ok(fallback);
    }
    number(v)
}

/// The EOS ids in order, merged from config and generation_config
/// (upstream config.zig:110  eos).
fn push_eos(c: &mut Config, v: &Value) -> Result<(), Error> {
    if v.is_null() {
        return Ok(());
    }
    if let Some(a) = v.as_array() {
        for id in a {
            push_eos(c, id)?;
        }
        return Ok(());
    }
    let id = integer(v, true)? as u32;
    if id >= c.vocab as u32 {
        return Err(Error::BadEos);
    }
    if c.is_eos(id) {
        return Ok(());
    }
    if c.eos.len() == MAX_EOS {
        return Err(Error::TooManyEos);
    }
    c.eos.push(id);
    Ok(())
}

/// The shape products must not overflow (upstream config.zig:126
/// shapeProducts).
fn shape_products(c: &Config) -> Result<(), Error> {
    let q = c.heads.checked_mul(c.head_dim).ok_or(Error::BadConfig)?;
    q.checked_mul(2).ok_or(Error::BadConfig)?;
    c.kv_heads.checked_mul(c.head_dim).ok_or(Error::BadConfig)?;
    let k = c.k_heads.checked_mul(c.dk).ok_or(Error::BadConfig)?;
    let v = c.v_heads.checked_mul(c.dv).ok_or(Error::BadConfig)?;
    let conv = k
        .checked_mul(2)
        .and_then(|k| k.checked_add(v))
        .ok_or(Error::BadConfig)?;
    conv.checked_mul(c.conv_kernel).ok_or(Error::BadConfig)?;
    v.checked_mul(c.dk)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::BadConfig)?;
    c.hidden
        .checked_mul(c.intermediate)
        .ok_or(Error::BadConfig)?;
    c.hidden.checked_mul(c.vocab).ok_or(Error::BadConfig)?;
    Ok(())
}

fn rules_error(e: qwen35_rules::Error) -> Error {
    match e {
        qwen35_rules::Error::UnsupportedActivation => Error::UnsupportedActivation,
        qwen35_rules::Error::UnsupportedAttentionGate => Error::UnsupportedAttentionGate,
        qwen35_rules::Error::UnsupportedStateType => Error::UnsupportedStateType,
        qwen35_rules::Error::BadTiedHead => Error::BadTiedHead,
    }
}

fn layers_error(e: qwen35_layers::Error) -> Error {
    match e {
        qwen35_layers::Error::BadLayerTypes => Error::BadLayerTypes,
        qwen35_layers::Error::UnsupportedLayerTypes => Error::UnsupportedLayerTypes,
        qwen35_layers::Error::BadFullAttentionInterval => Error::BadFullAttentionInterval,
        qwen35_layers::Error::LayerTypesContradictFullAttentionInterval => {
            Error::LayerTypesContradictFullAttentionInterval
        }
    }
}

fn sensenova_error(e: tensorfold_sensenova::config::Error) -> Error {
    use tensorfold_sensenova::config::Error as E;
    match e {
        E::InvalidConfig | E::Json | E::Io => Error::InvalidConfig,
        E::UnsupportedModel => Error::UnsupportedModel,
        E::MissingField => Error::MissingField,
        E::BadLoopSettings => Error::BadLoopSettings,
        E::BadMhcConfig => Error::BadMhcConfig,
        E::MhcCrossesLoopBoundary => Error::MhcCrossesLoopBoundary,
        E::BadLayerTypes => Error::BadLayerTypes,
        E::UnsupportedLayerTypes => Error::UnsupportedLayerTypes,
        E::BadFullAttentionInterval => Error::BadFullAttentionInterval,
        E::LayerTypesContradictFullAttentionInterval => {
            Error::LayerTypesContradictFullAttentionInterval
        }
        E::MissingFullAttention => Error::MissingFullAttention,
        E::BadRopeConfig => Error::BadRopeConfig,
        E::MaxPositionExceedsCeiling => Error::MaxPositionExceedsCeiling,
        E::BadTiedHead => Error::BadTiedHead,
        E::BadEos => Error::BadEos,
        E::MissingEos => Error::MissingEos,
        E::TooManyEos => Error::TooManyEos,
        E::InvalidLoopCount => Error::InvalidLoopCount,
        E::TooManyExecutionSteps => Error::TooManyExecutionSteps,
    }
}

fn rope_typed(rope: Option<&Map<String, Value>>) -> bool {
    let Some(r) = rope else {
        return false;
    };
    for key in ["rope_type", "type"] {
        if let Some(v) = r.get(key) {
            if v.as_str() != Some("default") {
                return true;
            }
        }
    }
    false
}

/// The text config from config.json's text_config and generation.json's EOS
/// (upstream config.zig:141  parse; unknown or vision fields are ignored).
///
/// # Errors
/// The config refusals upstream's `parse` carries.
pub fn parse(json: &[u8], generation: Option<&[u8]>) -> Result<Config, Error> {
    parse_options(json, generation, false)
}

/// `parse`, admitting a dense tied head when `allow_tied`; a routed tied head
/// stays refused (upstream `config.zig:301  parseTied`).
///
/// # Errors
/// The config refusals upstream's `parseTied` carries.
pub fn parse_tied(
    json: &[u8],
    generation: Option<&[u8]>,
    allow_tied: bool,
) -> Result<Config, Error> {
    parse_options(json, generation, allow_tied)
}

fn parse_options(
    json: &[u8],
    generation: Option<&[u8]>,
    allow_tied: bool,
) -> Result<Config, Error> {
    let root_value: Value = serde_json::from_slice(json).map_err(|_| Error::BadConfig)?;
    let root = object(&root_value)?;
    let t = match root.get("text_config") {
        Some(v) => object(v)?,
        None => root,
    };
    let root_model = root.get("model_type");
    if root_model.and_then(Value::as_str) == Some("sensenova_loop_text") {
        return Err(Error::NotQwenDense);
    }
    let looped = root_model.and_then(Value::as_str) == Some("sensenova_loop");
    let model_value = if looped {
        root_model.ok_or(Error::BadConfig)?
    } else {
        t.get("model_type").or(root_model).ok_or(Error::BadConfig)?
    };
    let model = model_value.as_str().ok_or(Error::NotQwenDense)?;
    let routed = if looped {
        false
    } else {
        match model {
            "qwen3_5" | "qwen3_5_text" => false,
            "qwen3_5_moe" | "qwen3_5_moe_text" => true,
            _ => return Err(Error::NotQwenDense),
        }
    };
    let experts = match t.get("num_experts") {
        Some(v) => integer(v, true)?,
        None => 0,
    };
    if routed != (experts != 0) {
        return Err(Error::NotQwenDense);
    }
    let tied_head =
        qwen35_rules::tied(root, t, qwen35_rules::Backend::Metal27).map_err(rules_error)?;
    if tied_head && (!allow_tied || routed) {
        return Err(Error::TiedEmbeddingHead);
    }
    qwen35_rules::check(t, qwen35_rules::Backend::Metal27).map_err(rules_error)?;
    let heads = required(t, "num_attention_heads")?;
    let hidden = required(t, "hidden_size")?;
    let head_dim = match t.get("head_dim") {
        Some(v) if v.is_null() || v.as_i64() == Some(0) => hidden / heads,
        Some(v) => integer(v, false)?,
        None => hidden / heads,
    };
    let rope = match t.get("rope_parameters") {
        Some(v) if !v.is_null() => Some(object(v)?),
        _ => None,
    };
    let host_rope = if t.contains_key("rope_scaling") {
        t
    } else {
        root
    };
    let legacy_scaling = host_rope.get("rope_scaling").is_some_and(|v| !v.is_null());
    if !looped && (rope_typed(rope) || legacy_scaling) {
        return Err(Error::UnsupportedRopeScaling);
    }
    let factor = match rope {
        Some(r) => optional(
            r,
            "partial_rotary_factor",
            optional(t, "partial_rotary_factor", 0.25)?,
        )?,
        None => optional(t, "partial_rotary_factor", 0.25)?,
    };
    if factor <= 0.0 || factor > 1.0 {
        return Err(Error::BadConfig);
    }
    let intermediate = if routed {
        required(t, "shared_expert_intermediate_size")?
    } else {
        required(t, "intermediate_size")?
    };
    let mut c = Config {
        hidden,
        intermediate,
        layers: required(t, "num_hidden_layers")?,
        vocab: required(t, "vocab_size")?,
        heads,
        kv_heads: required(t, "num_key_value_heads")?,
        head_dim,
        k_heads: required(t, "linear_num_key_heads")?,
        v_heads: required(t, "linear_num_value_heads")?,
        dk: required(t, "linear_key_head_dim")?,
        dv: required(t, "linear_value_head_dim")?,
        conv_kernel: required(t, "linear_conv_kernel_dim")?,
        eps: optional(t, "rms_norm_eps", 1e-6)? as f32,
        rope_dims: (head_dim as f64 * factor) as usize,
        rope_theta: match rope {
            Some(r) => optional(r, "rope_theta", optional(t, "rope_theta", 10_000_000.0)?)?,
            None => optional(t, "rope_theta", 10_000_000.0)?,
        },
        mrope_section: [11, 11, 10],
        kinds: vec![Kind::Linear; MAX_LAYERS],
        eos: Vec::new(),
        max_position: 262_144,
        mrope_interleaved: true,
        rank: 0,
        ranks: 1,
        split_attention: false,
        looped: false,
        physical_layers: 0,
        exec_phys: (0..MAX_LAYERS).collect(),
        experts: 0,
        top_k: 0,
        moe_intermediate: 0,
        renorm: false,
        tied_head,
    };
    if routed {
        c.experts = experts;
        c.top_k = required(t, "num_experts_per_tok")?;
        c.moe_intermediate = required(t, "moe_intermediate_size")?;
        // absent means true, as Qwen3.5-MoE's reference config and the CUDA family read it
        c.renorm = match t.get("norm_topk_prob") {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(Error::BadConfig),
        };
        if c.experts > 256
            || c.top_k >= c.experts
            || c.top_k > 15
            || c.moe_intermediate != c.intermediate
        {
            return Err(Error::UnsupportedRouting);
        }
    }
    if let Some(v) = t.get("max_position_embeddings") {
        c.max_position = integer(v, false)?;
    } else if looped {
        if let Some(v) = root.get("max_position_embeddings") {
            c.max_position = integer(v, false)?;
        }
    }
    if looped {
        let res = crate::yarn::resolve(t, root, rope, c.rope_theta, c.max_position, None).map_err(
            |e| match e {
                crate::yarn::Error::UnsupportedRopeScaling => Error::UnsupportedRopeScaling,
                crate::yarn::Error::RopeYarnFactor => Error::RopeYarnFactor,
                crate::yarn::Error::RopeYarnConflict => Error::RopeYarnConflict,
                crate::yarn::Error::BadConfig => Error::BadConfig,
            },
        )?;
        c.max_position = res.ceiling;
    }
    if let Some(r) = rope {
        if let Some(v) = r.get("mrope_interleaved") {
            if v != &Value::Bool(true) {
                return Err(Error::UnsupportedMrope);
            }
            c.mrope_interleaved = v.as_bool().unwrap_or(true);
        }
    }
    if c.layers > MAX_LAYERS
        || c.head_dim == 0
        || c.heads % c.kv_heads != 0
        || c.v_heads % c.k_heads != 0
    {
        return Err(Error::BadConfig);
    }
    if !c.eps.is_finite()
        || c.eps <= 0.0
        || c.rope_theta <= 0.0
        || c.rope_dims == 0
        || c.rope_dims % 2 != 0
    {
        return Err(Error::BadConfig);
    }
    if let Some(r) = rope {
        if let Some(v) = r.get("mrope_section") {
            let Some(a) = v.as_array() else {
                return Err(Error::BadConfig);
            };
            if a.len() != 3 {
                return Err(Error::BadConfig);
            }
            for (i, x) in a.iter().enumerate() {
                c.mrope_section[i] = integer(x, true)?;
            }
        }
    }
    if looped {
        let sn = tensorfold_sensenova::config::Config::parse_with_generation(json, generation)
            .map_err(sensenova_error)?;
        let steps = sn.fill_plan(None).map_err(sensenova_error)?;
        c.looped = true;
        c.physical_layers = usize::from(sn.num_hidden_layers);
        c.layers = steps.len();
        if let Some(mhc) = sn.mhc {
            let scale32 = mhc.pre_scale as f32;
            if mhc.streams != 2
                || mhc.fixed_identity
                || mhc.iterations > MAX_MHC_ITERATIONS
                || !scale32.is_finite()
                || scale32 <= 0.0
            {
                return Err(Error::UnsupportedSenseNovaMhc);
            }
        }
        for (exec, st) in steps.iter().enumerate() {
            c.kinds[exec] = if st.is_linear {
                Kind::Linear
            } else {
                Kind::Attention
            };
            c.exec_phys[exec] = usize::from(st.phys);
        }
    } else {
        let mut full = vec![false; c.layers];
        qwen35_layers::read(&mut full, t).map_err(layers_error)?;
        for (i, f) in full.iter().enumerate() {
            c.kinds[i] = if *f { Kind::Attention } else { Kind::Linear };
        }
    }
    if let Some(v) = root.get("eos_token_id").or_else(|| t.get("eos_token_id")) {
        push_eos(&mut c, v)?;
    }
    if let Some(g) = generation {
        let g: Value = serde_json::from_slice(g).map_err(|_| Error::BadConfig)?;
        if let Some(v) = object(&g)?.get("eos_token_id") {
            push_eos(&mut c, v)?;
        }
    }
    if c.eos.is_empty() {
        return Err(Error::MissingEos);
    }
    shape_products(&c)?;
    Ok(c)
}

/// The fixture the tests ride (upstream config.zig's `fixture`).
pub const FIXTURE: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":97,
"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11]}"#;

/// The fixture with one key replaced (upstream's `edit`).
#[cfg(test)]
pub(crate) fn edit(key: &str, value: &Value) -> String {
    let mut p: Value = serde_json::from_str(FIXTURE).unwrap();
    p.as_object_mut()
        .unwrap()
        .insert(key.to_string(), value.clone());
    p.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat config preserves dimensions and interval schedule (upstream's
    /// first test).
    #[test]
    fn the_flat_config_preserves_dimensions_and_interval() {
        let c = parse(FIXTURE.as_bytes(), None).unwrap();
        assert_eq!(128, c.q_dim());
        assert_eq!(32, c.kv_dim());
        assert_eq!(128, c.gdn_qkv_dim());
        assert_eq!(Kind::Linear, c.kind(0));
        assert_eq!(Kind::Attention, c.kind(3));
    }

    /// Nested config merges generation EOS in stable order (upstream's
    /// second test).
    #[test]
    fn the_nested_config_merges_generation_eos_in_order() {
        let text = format!(
            "{{\"model_type\":\"qwen3_5\",\"eos_token_id\":[11,2],\"text_config\":{}}}",
            FIXTURE
        );
        let c = parse(text.as_bytes(), Some(br#"{"eos_token_id":[2,3,11]}"#)).unwrap();
        assert_eq!(&[11u32, 2, 3], &c.eos[..]);
        assert!(c.is_eos(3) && !c.is_eos(4));
    }

    /// Explicit layer types preserve their order (upstream's third test).
    #[test]
    fn the_explicit_layer_types_preserve_their_order() {
        let json = edit(
            "layer_types",
            &Value::Array(vec![
                Value::String("full_attention".into()),
                Value::String("linear_attention".into()),
                Value::String("full_attention".into()),
                Value::String("linear_attention".into()),
            ]),
        );
        let c = parse(json.as_bytes(), None).unwrap();
        assert_eq!(
            &[Kind::Attention, Kind::Linear, Kind::Attention, Kind::Linear],
            &c.kinds[..4]
        );
    }

    /// Null layer types read as absent; a contradicting interval refuses by
    /// both names (upstream config_test.zig:54).
    #[test]
    fn null_layer_types_read_as_absent_and_a_contradicting_interval_refuses() {
        let absent = edit("layer_types", &Value::Null);
        let c = parse(absent.as_bytes(), None).unwrap();
        assert_eq!(
            &[Kind::Linear, Kind::Linear, Kind::Linear, Kind::Attention],
            &c.kinds[..4]
        );
        let mut p: Value = serde_json::from_str(FIXTURE).unwrap();
        let obj = p.as_object_mut().unwrap();
        obj.insert(
            "layer_types".into(),
            serde_json::json!([
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention"
            ]),
        );
        obj.insert("full_attention_interval".into(), Value::Number(4.into()));
        let both = p.to_string();
        assert_eq!(
            parse(both.as_bytes(), None),
            Err(Error::LayerTypesContradictFullAttentionInterval)
        );
    }

    /// Rope parameters preserve precision and section metadata (upstream's
    /// fourth test).
    #[test]
    fn the_rope_parameters_preserve_precision() {
        let rope = serde_json::json!({"rope_theta":1234567.25,"partial_rotary_factor":0.5,"mrope_section":[2,1,1]});
        let json = edit("rope_parameters", &rope);
        let c = parse(json.as_bytes(), None).unwrap();
        assert_eq!(1234567.25, c.rope_theta);
        assert_eq!(8, c.rope_dims);
        assert_eq!(&[2usize, 1, 1], &c.mrope_section);
    }

    /// A scaled rope refuses; an explicit default is read (upstream
    /// config_test.zig:82).
    #[test]
    fn a_scaled_rope_refuses_and_an_explicit_default_is_read() {
        for text in [
            r#"{"rope_type":"yarn","factor":4.0,"rope_theta":10000000}"#,
            r#"{"type":"yarn","rope_theta":10000000}"#,
        ] {
            let rope: Value = serde_json::from_str(text).unwrap();
            let json = edit("rope_parameters", &rope);
            assert_eq!(
                parse(json.as_bytes(), None),
                Err(Error::UnsupportedRopeScaling)
            );
        }
        let scaling = serde_json::json!({"type":"yarn","factor":4.0});
        let scaled = edit("rope_scaling", &scaling);
        assert_eq!(
            parse(scaled.as_bytes(), None),
            Err(Error::UnsupportedRopeScaling)
        );
        let plain = serde_json::json!({"rope_type":"default","rope_theta":10000000});
        let json = edit("rope_parameters", &plain);
        parse(json.as_bytes(), None).unwrap();
    }

    const HF_FIXTURE: &str = r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":3072,"intermediate_size":1024,
"moe_intermediate_size":1024,"shared_expert_intermediate_size":1024,"num_experts":256,"num_experts_per_tok":8,
"num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
"linear_num_key_heads":16,"linear_num_value_heads":64,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}"#;

    const A3B_JSON: &str = r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":2048,
"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,"num_experts_per_tok":8,
"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"attn_output_gate":true,"eos_token_id":248044}}"#;

    /// A routed config reads its experts, the shared expert's width as the
    /// layer's and the routing flag (upstream config_test.zig:103).
    #[test]
    fn a_routed_config_reads_experts_shared_width_and_routing_flag() {
        let c = parse(HF_FIXTURE.as_bytes(), None).unwrap();
        assert!(c.moe());
        assert_eq!(256, c.experts);
        assert_eq!(8, c.top_k);
        assert_eq!(1024, c.moe_intermediate);
        assert_eq!(1024, c.intermediate);
        assert!(c.renorm);
        assert_eq!(Kind::Attention, c.kind(3));
        assert_eq!(Kind::Linear, c.kind(2));
        let dense_typed = HF_FIXTURE.replace("\"num_experts\":256", "\"num_experts\":0");
        assert_eq!(
            parse(dense_typed.as_bytes(), None),
            Err(Error::NotQwenDense)
        );
    }

    /// generation_config.json adds <|im_end|> to an HF-layout config's end ids
    /// (upstream config_test.zig:130).
    #[test]
    fn generation_config_adds_im_end_to_an_hf_layout_configs_end_ids() {
        let generation = br#"{"eos_token_id":[248046,248044]}"#;
        let merged = parse(HF_FIXTURE.as_bytes(), Some(generation)).unwrap();
        assert_eq!(&[248044u32, 248046], &merged.eos[..]);
        let alone = parse(HF_FIXTURE.as_bytes(), None).unwrap();
        assert_eq!(&[248044u32], &alone.eos[..]);
    }

    /// Qwen3.6-35B-A3B reads as routed experts of 512 over 2,048 (upstream
    /// config_test.zig:158).
    #[test]
    fn qwen36_35b_a3b_reads_as_routed_experts_of_512_over_2048() {
        let c = parse(A3B_JSON.as_bytes(), None).unwrap();
        assert!(c.moe());
        assert_eq!(2048, c.hidden);
        assert_eq!(512, c.intermediate);
        assert_eq!(512, c.moe_intermediate);
        assert_eq!(8, c.top_k);
        assert_eq!(32, c.v_heads);
        assert!(c.renorm);
        assert_eq!(Kind::Attention, c.kind(39));
        assert_eq!(Kind::Linear, c.kind(38));
    }

    /// A routed config refuses a rank split (upstream config_test.zig:171).
    #[test]
    fn a_routed_config_refuses_a_rank_split() {
        let mut c = Config::default();
        c.experts = 256;
        c.top_k = 8;
        c.moe_intermediate = c.intermediate;
        assert_eq!(split(&c, 0, 2, Mode::Full).err(), Some(Error::BadShard));
        assert_eq!(split(&c, 1, 2, Mode::Mlp).err(), Some(Error::BadShard));
    }

    /// Dense config refuses MoE and tied embedding heads (upstream's fifth
    /// test).
    #[test]
    fn the_dense_config_refuses_moe_and_tied_heads() {
        let moe = edit("num_experts", &serde_json::json!(8));
        assert!(matches!(
            parse(moe.as_bytes(), None),
            Err(Error::NotQwenDense)
        ));
        let tied = edit("tie_word_embeddings", &Value::Bool(true));
        assert!(matches!(
            parse(tied.as_bytes(), None),
            Err(Error::TiedEmbeddingHead)
        ));
    }

    /// A tied head parses only with its switch, dense (upstream
    /// config_test.zig:190).
    #[test]
    fn a_tied_head_parses_only_with_its_switch_dense() {
        let tied = edit("tie_word_embeddings", &Value::Bool(true));
        assert_eq!(
            parse_tied(tied.as_bytes(), None, false),
            Err(Error::TiedEmbeddingHead)
        );
        assert!(parse_tied(tied.as_bytes(), None, true).unwrap().tied_head);
        let untied = edit("tie_word_embeddings", &Value::Bool(false));
        assert!(!parse_tied(untied.as_bytes(), None, true).unwrap().tied_head);
    }

    /// Invalid scalar shapes and types fail without a cast trap (upstream's
    /// sixth test).
    #[test]
    fn the_invalid_scalars_refuse() {
        for v in [-1i64, 0, 4294967296] {
            let json = edit("hidden_size", &Value::Number(v.into()));
            assert!(
                matches!(parse(json.as_bytes(), None), Err(Error::BadConfig)),
                "{v}"
            );
        }
        let json = edit("hidden_size", &Value::Bool(true));
        assert!(matches!(
            parse(json.as_bytes(), None),
            Err(Error::BadConfig)
        ));
        let json = edit("num_hidden_layers", &Value::Number(129.into()));
        assert!(matches!(
            parse(json.as_bytes(), None),
            Err(Error::BadConfig)
        ));
    }

    /// Missing and out of vocabulary EOS fail (upstream's seventh test).
    #[test]
    fn the_eos_rules_pin() {
        let missing = edit("eos_token_id", &Value::Null);
        assert!(matches!(
            parse(missing.as_bytes(), None),
            Err(Error::MissingEos)
        ));
        let c = parse(missing.as_bytes(), Some(br#"{"eos_token_id":7}"#)).unwrap();
        assert!(c.is_eos(7));
        let wrong = edit("eos_token_id", &Value::Number(97.into()));
        assert!(matches!(parse(wrong.as_bytes(), None), Err(Error::BadEos)));
    }

    /// Malformed layer and rope metadata fail (upstream's eighth test).
    #[test]
    fn the_malformed_layer_and_rope_refuse() {
        let layers = edit("layer_types", &Value::Bool(true));
        assert!(matches!(
            parse(layers.as_bytes(), None),
            Err(Error::BadLayerTypes)
        ));
        let rope = edit("partial_rotary_factor", &serde_json::json!(2.0));
        assert!(matches!(
            parse(rope.as_bytes(), None),
            Err(Error::BadConfig)
        ));
        assert!(matches!(parse(b"[]", None), Err(Error::BadConfig)));
    }

    /// Head grouping requires complete key and value groups (upstream's
    /// ninth test).
    #[test]
    fn the_head_grouping_requires_complete_groups() {
        let attention = edit("num_key_value_heads", &Value::Number(3.into()));
        assert!(matches!(
            parse(attention.as_bytes(), None),
            Err(Error::BadConfig)
        ));
        let gdn = edit("linear_num_value_heads", &Value::Number(3.into()));
        assert!(matches!(parse(gdn.as_bytes(), None), Err(Error::BadConfig)));
    }

    /// Text execution refuses unsupported gates and activation contracts
    /// (upstream config_test.zig:247).
    #[test]
    fn the_gates_and_activations_refuse() {
        let gate = edit("attn_output_gate", &Value::Bool(false));
        assert!(matches!(
            parse(gate.as_bytes(), None),
            Err(Error::UnsupportedAttentionGate)
        ));
        let act = edit("output_gate_type", &Value::String("sigmoid".into()));
        assert!(matches!(
            parse(act.as_bytes(), None),
            Err(Error::UnsupportedAttentionGate)
        ));
        let state = edit("linear_attn_state_dtype", &Value::String("bfloat16".into()));
        assert!(matches!(
            parse(state.as_bytes(), None),
            Err(Error::UnsupportedStateType)
        ));
    }

    fn model27() -> Config {
        Config::default()
    }

    fn expect_span(span: Span, from: usize, len: usize) {
        assert_eq!(from, span.from);
        assert_eq!(len, span.len);
    }

    /// A full shard takes whole heads and boundary-aligned row blocks
    /// (upstream config_test.zig:286).
    #[test]
    fn a_full_shard_takes_whole_heads_and_boundary_aligned_row_blocks() {
        let d = model27();
        let s = split(&d, 1, 2, Mode::Full).unwrap();
        assert_eq!(64, s.local.layers);
        assert_eq!(12, s.local.heads);
        assert_eq!(2, s.local.kv_heads);
        assert_eq!(8, s.local.k_heads);
        assert_eq!(24, s.local.v_heads);
        assert_eq!(8704, s.local.intermediate);
        assert_eq!(124160, s.local.vocab);
        assert!(s.splits_attention());
        expect_span(s.q_rows(), 6144, 6144);
        assert_eq!(0, s.q_rows().from % (2 * s.global.head_dim));
        expect_span(s.kv_rows(), 512, 512);
        let blocks = s.qkv_spans();
        expect_span(blocks[0], 1024, 1024);
        expect_span(blocks[1], 3072, 1024);
        expect_span(blocks[2], 7168, 3072);
        assert_eq!(5120, blocks[0].len + blocks[1].len + blocks[2].len);
        let conv = s.conv_spans();
        for (want, got) in blocks.iter().zip(conv.iter()) {
            expect_span(*got, want.from, want.len);
        }
        expect_span(s.z_rows(), 3072, 3072);
        expect_span(s.value_rows(), 24, 24);
        expect_span(s.ab_rows(), 0, 48);
        expect_span(s.intermediate_rows(), 8704, 8704);
        expect_span(s.vocab_rows(), 124160, 124160);
        expect_span(s.output_rows(), 2560, 2560);
    }

    /// The embedding bound is the whole table on a pair rank, not the shard's
    /// width (upstream config_test.zig:320).
    #[test]
    fn the_embedding_bound_is_the_whole_table_on_a_pair_rank() {
        let d = model27();
        let s = split(&d, 1, 2, Mode::Full).unwrap();
        assert_eq!(124160, s.local.vocab);
        assert_eq!(248320, embed_bound(&s.local, 248320).unwrap());
        assert_eq!(248320, embed_bound(&s.global, 248320).unwrap());
        assert_eq!(
            embed_bound(&s.local, 124159).err(),
            Some(Error::BadEmbedding)
        );
    }

    /// Rank 0's blocks start at the tensor's front (upstream
    /// config_test.zig:331).
    #[test]
    fn rank_zeros_blocks_start_at_the_tensors_front() {
        let d = model27();
        let s = split(&d, 0, 2, Mode::Full).unwrap();
        expect_span(s.q_rows(), 0, 6144);
        expect_span(s.kv_rows(), 0, 512);
        let blocks = s.qkv_spans();
        expect_span(blocks[0], 0, 1024);
        expect_span(blocks[1], 2048, 1024);
        expect_span(blocks[2], 4096, 3072);
        expect_span(s.z_rows(), 0, 3072);
        expect_span(s.value_rows(), 0, 24);
        expect_span(s.output_rows(), 0, 2560);
    }

    /// The GDN qkv blocks tile the global tensor exactly across ranks
    /// (upstream config_test.zig:345).
    #[test]
    fn the_gdn_qkv_blocks_tile_the_global_tensor_exactly_across_ranks() {
        let mut seen = [false; 10240];
        for r in 0..2u32 {
            let d = model27();
            let s = split(&d, r, 2, Mode::Full).unwrap();
            for span in s.qkv_spans() {
                assert!(span.end() <= seen.len());
                for hit in &mut seen[span.from..span.end()] {
                    assert!(!*hit);
                    *hit = true;
                }
            }
        }
        assert!(seen.iter().all(|hit| *hit));
    }

    /// An mlp shard replicates attention and splits only the mlp and the head
    /// (upstream config_test.zig:361).
    #[test]
    fn an_mlp_shard_replicates_attention_and_splits_only_the_mlp_and_head() {
        let d = model27();
        let s = split(&d, 1, 2, Mode::Mlp).unwrap();
        assert!(!s.splits_attention());
        assert_eq!(24, s.local.heads);
        assert_eq!(4, s.local.kv_heads);
        assert_eq!(16, s.local.k_heads);
        assert_eq!(48, s.local.v_heads);
        assert_eq!(8704, s.local.intermediate);
        assert_eq!(124160, s.local.vocab);
        expect_span(s.q_rows(), 0, 12288);
        expect_span(s.kv_rows(), 0, 1024);
        let blocks = s.qkv_spans();
        expect_span(blocks[0], 0, 2048);
        expect_span(blocks[1], 2048, 2048);
        expect_span(blocks[2], 4096, 6144);
        expect_span(s.z_rows(), 0, 6144);
        expect_span(s.ab_rows(), 0, 48);
        expect_span(s.value_rows(), 0, 48);
        expect_span(s.intermediate_rows(), 8704, 8704);
        expect_span(s.output_rows(), 0, 5120);
    }

    /// The fused zba row keeps the tiled projection and each rank's a and b
    /// (upstream config_test.zig:386).
    #[test]
    fn the_fused_zba_row_keeps_the_tiled_projection_and_each_ranks_a_and_b() {
        for mode in [Mode::Full, Mode::Mlp] {
            let d = model27();
            let s = split(&d, 1, 2, mode).unwrap();
            let c = &s.local;
            assert_eq!(0, c.zba_dim() % 32);
            let whole_attention = mode == Mode::Mlp;
            let ranks = c.ranks as usize;
            let b_width = if whole_attention {
                c.v_heads
            } else {
                c.v_heads * ranks
            };
            let head0 = if whole_attention { 0 } else { c.v_heads };
            assert_eq!(c.gdn_value_dim() + 2 * b_width, c.zba_dim());
            assert_eq!(c.gdn_value_dim() + head0, c.zba_b());
            assert_eq!(c.gdn_value_dim() + b_width + head0, c.zba_a());
            assert_eq!(c.zba_dim(), c.zba_a() + c.v_heads);
            let e = model27();
            let z = split(&e, 0, 2, mode).unwrap();
            assert_eq!(z.local.gdn_value_dim(), z.local.zba_b());
            assert_eq!(z.local.gdn_value_dim() + 48, z.local.zba_a());
        }
        let u = model27();
        assert_eq!(6144, u.zba_b());
        assert_eq!(6192, u.zba_a());
        assert_eq!(6240, u.zba_dim());
    }
}
