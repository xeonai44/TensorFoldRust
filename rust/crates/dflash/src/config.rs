//! DFlash2 is a separate GQA contract (five layers over the 27B's taps, six
//! over Ornith's eight), not the target's.
//!
//! Port of `zig/src/families/dflash/config.zig` (482 lines) and
//! `qwen4_config_test.zig` (44 lines).

use serde_json::{Map, Value};

pub const REPOSITORY: &str = "z-lab/Qwen3.8-27B-DFlash2";
pub const MAX_TAPS: usize = 8;
/// The 27B drafter's taps (five); `tap_count` says how many of a config's
/// `taps` are in use.
pub const TAP_IDS: [u32; MAX_TAPS] = [5, 19, 33, 47, 61, 0, 0, 0];
/// incoai/Ornith-1.5-122B-DFlash2: six layers over Ornith-1.5-122B's 48, a
/// block of 16.
pub const FLINT_TAP_IDS: [u32; MAX_TAPS] = [5, 15, 26, 36, 46, 0, 0, 0];
pub const ORNITH_TAP_IDS: [u32; MAX_TAPS] = [1, 7, 14, 20, 26, 32, 39, 45];
/// incoai/Qwen3.8-Flash-Next-DFlash2: five layers over Flash Next's 48,
/// averaged over four streams.
pub const FLASHNEXT_TAP_IDS: [u32; MAX_TAPS] = [5, 15, 25, 35, 45, 0, 0, 0];

/// DFlash2 (conv kernels and a candidate selector) or z-lab's DFlash v1 (a
/// plain qwen3 body, taps fused by fc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Dflash2,
    V1,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftTaps,
    DraftForAnotherTarget,
    DraftTargetLayersMissing,
    NotStockDFlash2,
    UnsupportedQwen4Draft,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftConfig => "BadDraftConfig",
            Error::UnsupportedDraftTaps => "UnsupportedDraftTaps",
            Error::DraftForAnotherTarget => "DraftForAnotherTarget",
            Error::DraftTargetLayersMissing => "DraftTargetLayersMissing",
            Error::NotStockDFlash2 => "NotStockDFlash2",
            Error::UnsupportedQwen4Draft => "UnsupportedQwen4Draft",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub variant: Variant,
    pub causal: bool,
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub vocab: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub target_layers: u32,
    pub block: u32,
    pub mask: u32,
    pub window: u32,
    pub group: u32,
    pub conv: u32,
    pub rank: u32,
    pub topk: u32,
    pub eps: f32,
    pub theta: f64,
    pub taps: [u32; MAX_TAPS],
    pub tap_count: u32,
    /// v1: the layers whose layer_types entry is full_attention (DFlash2
    /// layers are all sliding).
    pub full: [bool; 8],
    /// v1: the positions a stream's drafter context keeps (its full layers
    /// see all of them; 0: the window).
    pub history: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            variant: Variant::Dflash2,
            causal: false,
            hidden: 5120,
            intermediate: 17408,
            layers: 5,
            vocab: 248320,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            target_layers: 64,
            block: 8,
            mask: 248070,
            window: 2048,
            group: 16,
            conv: 2,
            rank: 256,
            topk: 16,
            eps: 1e-6,
            theta: 10000000.0,
            taps: TAP_IDS,
            tap_count: 5,
            full: [false; 8],
            history: 0,
        }
    }
}

impl Config {
    /// Positions kept: the ring's rows and the full layers' context; sliding
    /// layers see the last `window` - 1.
    #[must_use]
    pub fn span(&self) -> u32 {
        if self.variant == Variant::V1 && self.history > self.window {
            self.history
        } else {
            self.window
        }
    }

    /// Rows layer `i` attends behind its block: its own window, or the whole
    /// span for a full layer.
    #[must_use]
    pub fn layer_window(&self, i: usize) -> u32 {
        if self.full[i] { self.span() } else { self.window }
    }

    /// A ring row: v1 keeps fused, normed taps (fc and hidden_norm ran in the
    /// taps pass); DFlash2 keeps raw taps.
    #[must_use]
    pub fn ring_width(&self) -> u32 {
        if self.variant == Variant::V1 {
            self.hidden
        } else {
            self.tap_width()
        }
    }

    #[must_use]
    pub fn q_width(&self) -> u32 {
        self.heads * self.head_dim
    }

    #[must_use]
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    #[must_use]
    pub fn tap_width(&self) -> u32 {
        self.hidden * self.tap_count
    }

    #[must_use]
    pub fn tap_ids(&self) -> &[u32] {
        &self.taps[..self.tap_count as usize]
    }

    #[must_use]
    pub fn dynamic_width(&self) -> u32 {
        4 * (self.hidden / self.group)
    }

    #[must_use]
    pub fn depth(&self) -> u32 {
        self.block - 1
    }

    /// DFlash2: 15 a layer and six globals; v1: 11 a layer beside fc,
    /// hidden_norm and norm.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        if self.variant == Variant::V1 {
            11 * self.layers as usize + 3
        } else {
            15 * self.layers as usize + 6
        }
    }

    /// DFlash2: seven linears and two conv projections a layer, fc and the
    /// selector's projection; v1: seven and fc.
    #[must_use]
    pub fn linear_count(&self) -> usize {
        if self.variant == Variant::V1 {
            7 * self.layers as usize + 1
        } else {
            9 * self.layers as usize + 2
        }
    }

    /// Upstream: `config.zig:104  pub fn check`.
    ///
    /// # Errors
    /// The geometry or tap refusal.
    pub fn check(&self) -> Result<()> {
        if self.variant == Variant::V1 {
            return self.check_v1();
        }
        let dimensions = [
            self.hidden,
            self.intermediate,
            self.layers,
            self.vocab,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.target_layers,
            self.group,
            self.rank,
            self.topk,
        ];
        for n in dimensions {
            if n == 0 {
                return Err(Error::BadDraftConfig);
            }
        }
        if self.hidden % 64 != 0
            || self.intermediate % 64 != 0
            || self.hidden % self.group != 0
            || self.heads % self.kv_heads != 0
            || self.head_dim % 2 != 0
            || (self.block != 8 && self.block != 16)
            || self.conv != 2
            || self.layers > 8
            || self.mask >= self.vocab
            || self.topk > self.vocab
            || self.window < self.block
        {
            return Err(Error::BadDraftConfig);
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.theta.is_finite() || self.theta <= 0.0
        {
            return Err(Error::BadDraftConfig);
        }
        if self.tap_count == 0 || self.tap_count > MAX_TAPS as u32 {
            return Err(Error::BadDraftConfig);
        }
        if self.target_layers == 64 && self.tap_ids() != &TAP_IDS[..5] {
            return Err(Error::UnsupportedDraftTaps);
        }
        for (i, &tap) in self.tap_ids().iter().enumerate() {
            for &previous in &self.tap_ids()[..i] {
                if tap == previous {
                    return Err(Error::UnsupportedDraftTaps);
                }
            }
        }
        for &i in self.tap_ids() {
            if i >= self.target_layers {
                return Err(Error::BadDraftConfig);
            }
        }
        let q = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadDraftConfig)?;
        let _ = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadDraftConfig)?;
        let _ = self
            .hidden
            .checked_mul(self.tap_count)
            .ok_or(Error::BadDraftConfig)?;
        let _ = (self.hidden / self.group)
            .checked_mul(4)
            .ok_or(Error::BadDraftConfig)?;
        if q % 64 != 0 {
            return Err(Error::BadDraftConfig);
        }
        Ok(())
    }

    /// The drafters name in the serving and startup lines: DFlash for z-labs
    /// v1 layout, DFlash2 for its successor.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        if self.variant == Variant::V1 {
            "DFlash"
        } else {
            "DFlash2"
        }
    }

    /// A draft reads one target's taps and vocabulary: its width, vocabulary
    /// and tapped depth.
    ///
    /// # Errors
    /// [`Error::DraftForAnotherTarget`] when the parent differs.
    pub fn bind(&self, hidden: usize, vocab: usize, layers: usize) -> Result<()> {
        if hidden != self.hidden as usize
            || vocab != self.vocab as usize
            || layers != self.target_layers as usize
        {
            return Err(Error::DraftForAnotherTarget);
        }
        Ok(())
    }

    /// v1 has no conv kernels and no selector (group, conv and rank zero);
    /// its lattice keeps the head's top-k.
    fn check_v1(&self) -> Result<()> {
        let dimensions = [
            self.hidden,
            self.intermediate,
            self.layers,
            self.vocab,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.target_layers,
            self.topk,
            self.tap_count,
        ];
        for n in dimensions {
            if n == 0 {
                return Err(Error::BadDraftConfig);
            }
        }
        if self.group != 0 || self.conv != 0 || self.rank != 0 {
            return Err(Error::BadDraftConfig);
        }
        if self.hidden % 64 != 0
            || self.intermediate % 64 != 0
            || self.heads % self.kv_heads != 0
            || self.head_dim % 2 != 0
            || self.block < 2
            || self.block > 16
            || self.layers > 8
            || self.tap_count > MAX_TAPS as u32
            || self.mask >= self.vocab
            || self.topk > 16
            || self.topk > self.vocab
            || self.window < self.block
        {
            return Err(Error::BadDraftConfig);
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.theta.is_finite() || self.theta <= 0.0
        {
            return Err(Error::BadDraftConfig);
        }
        for &i in &self.taps[..self.tap_count as usize] {
            if i >= self.target_layers {
                return Err(Error::BadDraftConfig);
            }
        }
        for (i, &tap) in self.taps[..self.tap_count as usize].iter().enumerate() {
            for &previous in &self.taps[..i] {
                if tap == previous {
                    return Err(Error::UnsupportedDraftTaps);
                }
            }
        }
        for &unused in &self.taps[self.tap_count as usize..] {
            if unused != 0 {
                return Err(Error::BadDraftConfig);
            }
        }
        for &unused in &self.full[self.layers as usize..] {
            if unused {
                return Err(Error::BadDraftConfig);
            }
        }
        let q = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadDraftConfig)?;
        let _ = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::BadDraftConfig)?;
        let _ = self
            .hidden
            .checked_mul(self.tap_count)
            .ok_or(Error::BadDraftConfig)?;
        if q % 64 != 0 {
            return Err(Error::BadDraftConfig);
        }
        Ok(())
    }

    /// Published Qwen, Ornith and Flint shapes admitted by the shared Metal
    /// draft runtime.
    ///
    /// # Errors
    /// The geometry, causal or stock-shape refusal.
    pub fn require_stock(&self) -> Result<()> {
        self.check()?;
        if self.causal {
            return Err(Error::NotStockDFlash2);
        }
        let stock = self.hidden == 5120
            && self.intermediate == 17408
            && self.layers == 5
            && self.heads == 32
            && self.kv_heads == 8
            && self.target_layers == 64
            && self.mask == 248070
            && self.block == 8
            && self.tap_count == 5;
        let ornith = self.hidden == 3072
            && self.intermediate == 9216
            && self.layers == 6
            && self.heads == 32
            && self.kv_heads == 8
            && self.target_layers == 48
            && self.mask == 248077
            && self.block == 16
            && self.tap_count == 8
            && self.tap_ids() == &ORNITH_TAP_IDS[..8];
        let flint = self.hidden == 2048
            && self.intermediate == 6144
            && self.layers == 5
            && self.heads == 32
            && self.kv_heads == 8
            && self.target_layers == 49
            && self.vocab == 150144
            && self.mask == 150019
            && self.block == 8
            && self.tap_count == 5
            && self.theta == 10000.0
            && self.tap_ids() == &FLINT_TAP_IDS[..5];
        if flint
            && self.head_dim == 128
            && self.window == 2048
            && self.group == 16
            && self.conv == 2
            && self.rank == 256
            && self.topk == 16
            && self.eps == 1e-6
        {
            return Ok(());
        }
        if self.vocab != 248320
            || self.head_dim != 128
            || self.window != 2048
            || self.group != 16
            || self.conv != 2
            || self.rank != 256
            || self.topk != 16
            || self.eps != 1e-6
            || self.theta != 10000000.0
            || !(stock || ornith)
        {
            return Err(Error::NotStockDFlash2);
        }
        Ok(())
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or(Error::BadDraftConfig)
}

fn integer(o: &Map<String, Value>, name: &str) -> Result<u32> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    let n = v.as_u64().ok_or(Error::BadDraftConfig)?;
    u32::try_from(n).map_err(|_| Error::BadDraftConfig)
}

fn number(o: &Map<String, Value>, name: &str) -> Result<f64> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    let value = match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadDraftConfig)?,
        _ => return Err(Error::BadDraftConfig),
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::BadDraftConfig)
    }
}

fn text(o: &Map<String, Value>, name: &str, wanted: &str) -> Result<()> {
    match o.get(name) {
        Some(Value::String(s)) if s == wanted => Ok(()),
        _ => Err(Error::BadDraftConfig),
    }
}

/// The admitted parent a drafter's config is read against: its layer count is
/// the one the config must name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub layers: u32,
}

/// Match a declared layer count to the target. The causal profile also treats
/// null as unspecified.
fn target_layers(
    o: &Map<String, Value>,
    target: Option<Target>,
    nullable: bool,
) -> Result<u32> {
    let declared = o.get("num_target_layers");
    if declared.is_none() || (nullable && matches!(declared, Some(Value::Null))) {
        let t = target.ok_or(Error::DraftTargetLayersMissing)?;
        return Ok(t.layers);
    }
    let n = integer(o, "num_target_layers")?;
    if let Some(t) = target {
        if t.layers != n {
            return Err(Error::DraftForAnotherTarget);
        }
    }
    Ok(n)
}

/// A drafter's config read alone: every field its own, `num_target_layers`
/// included.
///
/// # Errors
/// The parse or admission refusal.
pub fn parse(raw: &[u8]) -> Result<Config> {
    parse_with(raw, None)
}

/// A drafter's config read against its admitted parent (`target`); every other
/// check is the context-free parse's.
///
/// # Errors
/// The parse or admission refusal.
pub fn parse_with(raw: &[u8], target: Option<Target>) -> Result<Config> {
    parse_profile(raw, target, false)
}

/// Read the published causal Qwen4 profile without admitting it to the stock
/// execution paths.
///
/// # Errors
/// The parse or admission refusal.
pub fn parse_qwen4(raw: &[u8], target: Target) -> Result<Config> {
    parse_profile(raw, Some(target), true)
}

fn parse_profile(raw: &[u8], target: Option<Target>, causal: bool) -> Result<Config> {
    let parsed: Value = serde_json::from_slice(raw).map_err(|_| Error::BadDraftConfig)?;
    let o = object(&parsed)?;
    let d = object(o.get("dflash_config").ok_or(Error::BadDraftConfig)?)?;
    let architectures = o.get("architectures").ok_or(Error::BadDraftConfig)?;
    if !causal {
        if let Value::Array(items) = architectures {
            if items.len() == 1
                && items[0].as_str() == Some("DFlashDraftModel")
            {
                return parse_v1(o, d, target);
            }
        }
    }
    if !matches!(architectures, Value::Array(items) if items.len() == 1 && items[0].as_str() == Some("DFlash2DraftModel"))
    {
        return Err(Error::BadDraftConfig);
    }
    text(o, "model_type", "qwen3")?;
    text(o, "dtype", "bfloat16")?;
    text(o, "hidden_act", "silu")?;
    for key in ["attention_bias", "tie_word_embeddings"] {
        match o.get(key) {
            Some(Value::Bool(false)) => {}
            _ => return Err(Error::BadDraftConfig),
        }
    }
    match o.get("is_causal") {
        Some(Value::Bool(v)) if *v == causal => {}
        _ => return Err(Error::BadDraftConfig),
    }
    match o.get("use_sliding_window") {
        Some(Value::Bool(true)) => {}
        _ => return Err(Error::BadDraftConfig),
    }
    if number(o, "attention_dropout")? != 0.0 {
        return Err(Error::BadDraftConfig);
    }
    let rope = object(o.get("rope_parameters").ok_or(Error::BadDraftConfig)?)?;
    text(rope, "rope_type", "default")?;
    if !causal {
        if let Some(v) = o.get("rope_scaling") {
            if !matches!(v, Value::Null) {
                return Err(Error::BadDraftConfig);
            }
        }
    }
    let mut c = Config {
        causal,
        hidden: integer(o, "hidden_size")?,
        intermediate: integer(o, "intermediate_size")?,
        layers: integer(o, "num_hidden_layers")?,
        vocab: integer(o, "vocab_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        target_layers: target_layers(o, target, causal)?,
        block: integer(d, "block_size")?,
        mask: integer(d, "mask_token_id")?,
        window: integer(o, "sliding_window")?,
        group: integer(d, "conv_group_size")?,
        conv: integer(d, "conv_kernel_size")?,
        rank: integer(d, "selector_rank")?,
        topk: integer(d, "selector_top_k")?,
        eps: number(o, "rms_norm_eps")? as f32,
        theta: number(rope, "rope_theta")?,
        ..Config::default()
    };
    let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
    let items = match taps {
        Value::Array(items) if !items.is_empty() && items.len() <= MAX_TAPS => items,
        _ => return Err(Error::BadDraftConfig),
    };
    c.tap_count = items.len() as u32;
    c.taps = [0; MAX_TAPS];
    for (i, v) in items.iter().enumerate() {
        let n = v.as_u64().ok_or(Error::BadDraftConfig)?;
        let n = u32::try_from(n).map_err(|_| Error::BadDraftConfig)?;
        c.taps[i] = n;
    }
    let types = o.get("layer_types").ok_or(Error::BadDraftConfig)?;
    let items = match types {
        Value::Array(items) if items.len() == c.layers as usize => items,
        _ => return Err(Error::BadDraftConfig),
    };
    for v in items {
        if v.as_str() != Some("sliding_attention") {
            return Err(Error::BadDraftConfig);
        }
    }
    if causal {
        check_qwen4(&c, o, d, rope)?;
    } else {
        c.require_stock()?;
    }
    Ok(c)
}

fn check_qwen4(
    c: &Config,
    o: &Map<String, Value>,
    d: &Map<String, Value>,
    rope: &Map<String, Value>,
) -> Result<()> {
    c.check()?;
    let expected = Config {
        causal: true,
        hidden: 2048,
        intermediate: 6144,
        heads: 16,
        kv_heads: 2,
        target_layers: 40,
        mask: 248077,
        taps: [19, 23, 27, 31, 35, 0, 0, 0],
        ..Config::default()
    };
    if *c != expected {
        return Err(Error::UnsupportedQwen4Draft);
    }
    if target_layers(d, Some(Target { layers: c.target_layers }), true)? != c.target_layers
        || integer(o, "block_size")? != c.block
        || integer(o, "draft_vocab_size")? != c.vocab
        || integer(o, "max_window_layers")? != c.layers
    {
        return Err(Error::BadDraftConfig);
    }
    text(d, "attention_mode", "gqa")?;
    for key in [
        "has_embed_tokens",
        "use_gemma_norm",
        "attention_sink_bias",
    ] {
        match o.get(key) {
            Some(Value::Bool(false)) => {}
            _ => return Err(Error::BadDraftConfig),
        }
    }
    match d.get("attention_sink_bias") {
        Some(Value::Bool(false)) => {}
        _ => return Err(Error::BadDraftConfig),
    }
    if number(d, "output_multiplier")? != 1.0 {
        return Err(Error::BadDraftConfig);
    }
    for key in [
        "projector_type",
        "attention_value_scale",
        "final_logit_softcapping",
    ] {
        if !matches!(d.get(key), Some(Value::Null)) {
            return Err(Error::BadDraftConfig);
        }
    }
    for key in ["is_neox_style", "rope_is_neox_style"] {
        match o.get(key) {
            Some(Value::Bool(true)) => {}
            _ => return Err(Error::BadDraftConfig),
        }
    }
    if number(o, "rope_theta")? != c.theta || number(o, "partial_rotary_factor")? != 1.0 {
        return Err(Error::BadDraftConfig);
    }
    let scaling = object(o.get("rope_scaling").ok_or(Error::BadDraftConfig)?)?;
    for alias in [rope, scaling] {
        text(alias, "rope_type", "default")?;
        match alias.get("use_fope") {
            Some(Value::Bool(false)) => {}
            _ => return Err(Error::BadDraftConfig),
        }
        if number(alias, "rope_theta")? != c.theta
            || number(alias, "partial_rotary_factor")? != 1.0
        {
            return Err(Error::BadDraftConfig);
        }
    }
    Ok(())
}

/// z-lab's DFlash v1 layout (DFlashDraftModel): its taps, block, mask and
/// layer kinds from the config.
fn parse_v1(
    o: &Map<String, Value>,
    d: &Map<String, Value>,
    target: Option<Target>,
) -> Result<Config> {
    text(o, "model_type", "qwen3")?;
    text(o, "dtype", "bfloat16")?;
    text(o, "hidden_act", "silu")?;
    for key in ["attention_bias", "tie_word_embeddings"] {
        match o.get(key) {
            Some(Value::Bool(false)) => {}
            _ => return Err(Error::BadDraftConfig),
        }
    }
    // the draft attends to its whole block both ways; a config that says
    // otherwise is not this reading
    if let Some(v) = o.get("is_causal") {
        match v {
            Value::Bool(false) => {}
            _ => return Err(Error::BadDraftConfig),
        }
    }
    for key in [
        "conv_group_size",
        "conv_kernel_size",
        "selector_rank",
        "selector_top_k",
    ] {
        if d.get(key).is_some() {
            return Err(Error::BadDraftConfig);
        }
    }
    match o.get("use_sliding_window") {
        Some(Value::Bool(true)) => {}
        _ => return Err(Error::BadDraftConfig),
    }
    if number(o, "attention_dropout")? != 0.0 {
        return Err(Error::BadDraftConfig);
    }
    let rope = object(o.get("rope_parameters").ok_or(Error::BadDraftConfig)?)?;
    text(rope, "rope_type", "default")?;
    if let Some(v) = o.get("rope_scaling") {
        if !matches!(v, Value::Null) {
            return Err(Error::BadDraftConfig);
        }
    }
    let mut c = Config {
        variant: Variant::V1,
        hidden: integer(o, "hidden_size")?,
        intermediate: integer(o, "intermediate_size")?,
        layers: integer(o, "num_hidden_layers")?,
        vocab: integer(o, "vocab_size")?,
        heads: integer(o, "num_attention_heads")?,
        kv_heads: integer(o, "num_key_value_heads")?,
        head_dim: integer(o, "head_dim")?,
        target_layers: target_layers(o, target, false)?,
        block: integer(d, "block_size")?,
        mask: integer(d, "mask_token_id")?,
        window: integer(o, "sliding_window")?,
        group: 0,
        conv: 0,
        rank: 0,
        topk: 16,
        eps: number(o, "rms_norm_eps")? as f32,
        theta: number(rope, "rope_theta")?,
        taps: [0; MAX_TAPS],
        tap_count: 0,
        ..Config::default()
    };
    let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
    let items = match taps {
        Value::Array(items) if !items.is_empty() && items.len() <= MAX_TAPS => items,
        _ => return Err(Error::BadDraftConfig),
    };
    for (i, v) in items.iter().enumerate() {
        let n = v.as_u64().ok_or(Error::BadDraftConfig)?;
        let n = u32::try_from(n).map_err(|_| Error::BadDraftConfig)?;
        c.taps[i] = n;
    }
    c.tap_count = items.len() as u32;
    if c.layers == 0 || c.layers > 8 {
        return Err(Error::BadDraftConfig);
    }
    let types = o.get("layer_types").ok_or(Error::BadDraftConfig)?;
    let items = match types {
        Value::Array(items) if items.len() == c.layers as usize => items,
        _ => return Err(Error::BadDraftConfig),
    };
    for (i, v) in items.iter().enumerate() {
        let s = v.as_str().ok_or(Error::BadDraftConfig)?;
        if s == "full_attention" {
            c.full[i] = true;
        } else if s != "sliding_attention" {
            return Err(Error::BadDraftConfig);
        }
    }
    c.check()?;
    Ok(c)
}

pub const FIXTURE: &str = concat!(
    "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\",\"dtype\":\"bfloat16\",\"hidden_act\":\"silu\",\n",
    "\"hidden_size\":5120,\"intermediate_size\":17408,\"num_hidden_layers\":5,\"vocab_size\":248320,\n",
    "\"num_attention_heads\":32,\"num_key_value_heads\":8,\"head_dim\":128,\"num_target_layers\":64,\n",
    "\"is_causal\":false,\"attention_bias\":false,\"tie_word_embeddings\":false,\"attention_dropout\":0.0,\n",
    "\"use_sliding_window\":true,\"sliding_window\":2048,\"rms_norm_eps\":0.000001,\n",
    "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000},\n",
    "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"],\n",
    "\"dflash_config\":{\"block_size\":8,\"mask_token_id\":248070,\"conv_group_size\":16,\"conv_kernel_size\":2,\n",
    "\"selector_rank\":256,\"selector_top_k\":16,\"target_layer_ids\":[5,19,33,47,61]}}\n"
);

// z-lab/Qwen3.5-9B-DFlash's config.json, as published (Ornith-1.5-9B-DFlash
// publishes the same file).
pub const V1_FIXTURE: &str = concat!(
    "{\"architectures\":[\"DFlashDraftModel\"],\"attention_bias\":false,\"attention_dropout\":0.0,\n",
    "\"auto_map\":{\"AutoModel\":\"dflash.DFlashDraftModel\"},\"bos_token_id\":null,\n",
    "\"dflash_config\":{\"block_size\":16,\"mask_token_id\":248077,\"target_layer_ids\":[1,5,9,13,17,21,25,29]},\n",
    "\"dtype\":\"bfloat16\",\"eos_token_id\":248044,\"head_dim\":128,\"hidden_act\":\"silu\",\"hidden_size\":4096,\n",
    "\"initializer_range\":0.02,\"intermediate_size\":12288,\n",
    "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\n",
    "\"max_position_embeddings\":262144,\"max_window_layers\":6,\"model_type\":\"qwen3\",\"num_attention_heads\":32,\n",
    "\"num_hidden_layers\":6,\"num_key_value_heads\":8,\"num_target_layers\":32,\"pad_token_id\":null,\"rms_norm_eps\":1e-06,\n",
    "\"rope_parameters\":{\"rope_theta\":10000000,\"rope_type\":\"default\"},\"sliding_window\":4096,\"tie_word_embeddings\":false,\n",
    "\"transformers_version\":\"5.7.0\",\"use_cache\":true,\"use_sliding_window\":true,\"vocab_size\":248320}\n"
);

#[cfg(test)]
const QWEN4_FIXTURE: &str = concat!(
    "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\",\"dtype\":\"bfloat16\",\"hidden_act\":\"silu\",\n",
    "\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":5,\"vocab_size\":248320,\"draft_vocab_size\":248320,\n",
    "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":128,\"num_target_layers\":null,\"rms_norm_eps\":1e-6,\n",
    "\"is_causal\":true,\"attention_bias\":false,\"tie_word_embeddings\":false,\"has_embed_tokens\":false,\n",
    "\"use_gemma_norm\":false,\"attention_sink_bias\":false,\"attention_dropout\":0,\"is_neox_style\":true,\n",
    "\"rope_is_neox_style\":true,\"use_sliding_window\":true,\"sliding_window\":2048,\"max_window_layers\":5,\"block_size\":8,\n",
    "\"rope_theta\":10000000,\"partial_rotary_factor\":1.0,\n",
    "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":1.0,\"use_fope\":false},\n",
    "\"rope_scaling\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":1.0,\"use_fope\":false},\n",
    "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"],\n",
    "\"dflash_config\":{\"num_target_layers\":null,\"block_size\":8,\"mask_token_id\":248077,\"attention_mode\":\"gqa\",\n",
    "\"conv_group_size\":16,\"conv_kernel_size\":2,\"selector_rank\":256,\"selector_top_k\":16,\"target_layer_ids\":[19,23,27,31,35],\n",
    "\"output_multiplier\":1.0,\"attention_sink_bias\":false,\"projector_type\":null,\"attention_value_scale\":null,\n",
    "\"final_logit_softcapping\":null}}\n"
);

#[cfg(test)]
const FLINT_FIXTURE: &str = include_str!("../fixtures/flint_fixture.json");

/// `text` without its `"num_target_layers":N,` field, as a release that leaves
/// it out writes it.
#[must_use]
pub fn omit_target_layers(config: &str) -> String {
    let at = config.find("\"num_target_layers\":").expect("field");
    let end = config[at..]
        .find(',')
        .map(|off| at + off + 1)
        .expect("comma");
    format!("{}{}", &config[..at], &config[end..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edited(fixture: &str, from: &str, to: &str) -> String {
        assert!(fixture.contains(from));
        fixture.replace(from, to)
    }

    /// Mirrors config.zig:296: stock contracts count 81 native tensors, 47
    /// eligible linears and seven mask predictions.
    #[test]
    fn stock_contracts_count81native_tensors47eligiblelinears_and_seven_mask_predictions() {
        let c = Config::default();
        c.require_stock().unwrap();
        assert_eq!(81, c.tensor_count());
        assert_eq!(47, c.linear_count());
        assert_eq!(7, c.depth());
    }

    /// Mirrors config.zig:305: both drafters keep main's epsilon and rope
    /// theta: either changed refuses the 27B's and Ornith's.
    #[test]
    fn both_drafters_keep_mains_epsilon_and_rope_theta() {
        let ornith = Config {
            hidden: 3072,
            intermediate: 9216,
            layers: 6,
            target_layers: 48,
            mask: 248077,
            block: 16,
            taps: ORNITH_TAP_IDS,
            tap_count: 8,
            ..Config::default()
        };
        ornith.require_stock().unwrap();
        for base in [Config::default(), ornith] {
            let mut c = base;
            c.eps = 1e-5;
            assert_eq!(Err(Error::NotStockDFlash2), c.require_stock());
            c = base;
            c.theta = 1000000.0;
            assert_eq!(Err(Error::NotStockDFlash2), c.require_stock());
        }
    }

    /// Mirrors config.zig:319: tap convention is fixed after decoder blocks
    /// and cannot be shifted.
    #[test]
    fn tap_convention_is_fixed_after_decoder_blocks_and_cannot_be_shifted() {
        let mut taps = TAP_IDS;
        taps[0] = 4;
        let c = Config { taps, ..Config::default() };
        assert_eq!(Err(Error::UnsupportedDraftTaps), c.check());
    }

    /// Mirrors config.zig:326: block slots and finite dimensions are admitted
    /// before operators.
    #[test]
    fn block_slots_and_finite_dimensions_are_admitted_before_operators() {
        let c = Config {
            block: 12,
            ..Config::default()
        };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
        let c = Config {
            hidden: 0,
            ..Config::default()
        };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
        let c = Config {
            eps: f32::NAN,
            ..Config::default()
        };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
    }

    /// Mirrors config.zig:339: actual nested cached schema resolves the stock
    /// noncausal draft and tap order.
    #[test]
    fn actual_nested_cached_schema_resolves_the_stock_noncausal_draft_and_tap_order() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(Config::default(), c);
    }

    /// Mirrors config.zig:344: a causal reading or changed native storage
    /// cannot silently become the default.
    #[test]
    fn a_causal_reading_or_changed_native_storage_cannot_silently_become_the_default() {
        let text_json = edited(FIXTURE, "\"is_causal\":false", "\"is_causal\":true");
        assert_eq!(Err(Error::BadDraftConfig), parse(text_json.as_bytes()));
    }

    /// Mirrors config.zig:352: a draft whose rope is scaled by a rope_scaling
    /// block is refused, not read as plain rope.
    #[test]
    fn a_draft_whose_rope_is_scaled_by_a_rope_scaling_block_is_refused() {
        let scaled = edited(
            FIXTURE,
            "\"layer_types\"",
            "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0},\"layer_types\"",
        );
        assert_eq!(Err(Error::BadDraftConfig), parse(scaled.as_bytes()));
    }

    /// Mirrors config.zig:359: Flint DFlash2 binds only its published target
    /// shape and post-block taps.
    #[test]
    fn flint_dflash2_binds_only_its_published_target_shape_and_post_block_taps() {
        let c = parse(FLINT_FIXTURE.as_bytes()).unwrap();
        c.bind(2048, 150144, 49).unwrap();
        assert_eq!(&FLINT_TAP_IDS[..5], c.tap_ids());
        assert_eq!(10240, c.tap_width());
        assert_eq!(81, c.tensor_count());
        assert_eq!(Err(Error::DraftForAnotherTarget), c.bind(5120, 248320, 64));
        let mut bad = c;
        bad.taps[0] -= 1;
        assert_eq!(Err(Error::NotStockDFlash2), bad.require_stock());
        bad = c;
        bad.theta = 10000000.0;
        assert_eq!(Err(Error::NotStockDFlash2), bad.require_stock());
    }

    /// Mirrors config.zig:386: a DFlash v1 config reads its own taps, layer
    /// kinds, block and window.
    #[test]
    fn a_dflash_v1_config_reads_its_own_taps_layer_kinds_block_and_window() {
        let c = parse(V1_FIXTURE.as_bytes()).unwrap();
        assert_eq!(Variant::V1, c.variant);
        assert_eq!(8, c.tap_count);
        assert_eq!(&[1, 5, 9, 13, 17, 21, 25, 29], &c.taps[..8]);
        assert_eq!(16, c.block);
        assert_eq!(15, c.depth());
        assert_eq!(248077, c.mask);
        assert_eq!(4096, c.window);
        assert_eq!(4096, c.hidden);
        assert_eq!(12288, c.intermediate);
        assert_eq!(6, c.layers);
        assert_eq!(32, c.target_layers);
        assert_eq!(
            &[false, false, false, false, false, true],
            &c.full[..6]
        );
        assert_eq!(32768, c.tap_width());
        assert_eq!(0, c.rank);
        assert_eq!(16, c.topk);
    }

    /// Mirrors config.zig:404: a DFlash v1 draft counts eleven tensors a
    /// layer and seven linears a layer beside fc.
    #[test]
    fn a_dflash_v1_draft_counts_eleven_tensors_a_layer_and_seven_linears_a_layer() {
        let c = parse(V1_FIXTURE.as_bytes()).unwrap();
        assert_eq!(69, c.tensor_count());
        assert_eq!(43, c.linear_count());
    }

    /// Mirrors config.zig:410: a DFlash v1 config whose taps fall past the
    /// target or repeat is refused.
    #[test]
    fn a_dflash_v1_config_whose_taps_fall_past_the_target_or_repeat_is_refused() {
        let past = edited(V1_FIXTURE, "25,29]", "25,32]");
        assert_eq!(Err(Error::BadDraftConfig), parse(past.as_bytes()));
        let repeated = edited(V1_FIXTURE, "25,29]", "25,25]");
        assert_eq!(Err(Error::UnsupportedDraftTaps), parse(repeated.as_bytes()));
    }

    /// Mirrors config.zig:419: a DFlash v1 config that asks for a causal draft
    /// is refused.
    #[test]
    fn a_dflash_v1_config_that_asks_for_a_causal_draft_is_refused() {
        let causal = edited(
            V1_FIXTURE,
            "\"attention_bias\":false",
            "\"attention_bias\":false,\"is_causal\":true",
        );
        assert_eq!(Err(Error::BadDraftConfig), parse(causal.as_bytes()));
    }

    /// Mirrors config.zig:424: a v1 draft keeps fused ring rows and gives its
    /// full layer the whole span.
    #[test]
    fn a_v1_draft_keeps_fused_ring_rows_and_gives_its_full_layer_the_whole_span() {
        let mut c = parse(V1_FIXTURE.as_bytes()).unwrap();
        assert_eq!(4096, c.ring_width());
        assert_eq!(4096, c.span());
        c.history = 32768;
        assert_eq!(32768, c.span());
        assert_eq!(4096, c.layer_window(0));
        assert_eq!(32768, c.layer_window(5));
    }

    /// Mirrors config.zig:436: DFlash2 keeps raw tap rows and its window
    /// everywhere.
    #[test]
    fn dflash2_keeps_raw_tap_rows_and_its_window_everywhere() {
        let c = Config {
            history: 32768,
            ..Config::default()
        };
        assert_eq!(25600, c.ring_width());
        assert_eq!(2048, c.layer_window(0));
        assert_eq!(2048, c.span());
    }

    /// Mirrors config.zig:444: the stock DFlash2 config keeps its five taps
    /// and twenty-five-thousand-wide rows.
    #[test]
    fn the_stock_dflash2_config_keeps_its_five_taps_and_rows() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(Variant::Dflash2, c.variant);
        assert_eq!(5, c.tap_count);
        assert_eq!(25600, c.tap_width());
    }

    /// Mirrors config.zig:451: a v1 config names its drafter DFlash, and
    /// DFlash2 stays DFlash2.
    #[test]
    fn a_v1_config_names_its_drafter_dflash_and_dflash2_stays_dflash2() {
        assert_eq!("DFlash", parse(V1_FIXTURE.as_bytes()).unwrap().kind());
        assert_eq!("DFlash2", parse(FIXTURE.as_bytes()).unwrap().kind());
    }

    /// Mirrors config.zig:462: DFlash target layers: an omitted count takes
    /// the parent's and gives the explicit config's plan.
    #[test]
    fn dflash_target_layers_an_omitted_count_takes_the_parents_and_gives_the_explicit_configs_plan() {
        for (text, layers) in [
            (FIXTURE, 64u32),
            (V1_FIXTURE, 32),
            (FLINT_FIXTURE, 49),
        ] {
            let omitted = omit_target_layers(text);
            let explicit = parse(text.as_bytes()).unwrap();
            assert_eq!(
                Ok(explicit),
                parse_with(
                    omitted.as_bytes(),
                    Some(Target { layers })
                )
            );
            assert_eq!(
                Ok(explicit),
                parse_with(text.as_bytes(), Some(Target { layers }))
            );
            assert_eq!(
                Err(Error::DraftTargetLayersMissing),
                parse(omitted.as_bytes())
            );
            assert_eq!(
                Err(Error::DraftForAnotherTarget),
                parse_with(text.as_bytes(), Some(Target { layers: layers + 1 }))
            );
            assert_eq!(
                Err(Error::DraftForAnotherTarget),
                parse_with(text.as_bytes(), Some(Target { layers: layers - 1 }))
            );
        }
    }

    /// Mirrors config.zig:469: DFlash target layers: a parent's count never
    /// widens the stock shapes, and taps must lie inside it.
    #[test]
    fn dflash_target_layers_a_parents_count_never_widens_the_stock_shapes_and_taps_must_lie_inside_it() {
        let omitted = omit_target_layers(FIXTURE);
        assert_eq!(
            Err(Error::NotStockDFlash2),
            parse_with(omitted.as_bytes(), Some(Target { layers: 65 }))
        );
        assert_eq!(
            Err(Error::BadDraftConfig),
            parse_with(omitted.as_bytes(), Some(Target { layers: 48 }))
        );
        let v1 = omit_target_layers(V1_FIXTURE);
        assert_eq!(
            Err(Error::BadDraftConfig),
            parse_with(v1.as_bytes(), Some(Target { layers: 24 }))
        );
        let repeated = edited(&v1, "[1,5,9,13,17,21,25,29]", "[1,5,9,13,17,21,25,25]");
        assert_eq!(
            Err(Error::UnsupportedDraftTaps),
            parse_with(repeated.as_bytes(), Some(Target { layers: 32 }))
        );
    }

    /// Mirrors qwen4_config_test.zig:22: causal Qwen4 binds to 40 target
    /// layers and stays out of stock draft admission.
    #[test]
    fn causal_qwen4_binds_to_40_target_layers_and_stays_out_of_stock_draft_admission() {
        let c = parse_qwen4(QWEN4_FIXTURE.as_bytes(), Target { layers: 40 }).unwrap();
        c.bind(2048, 248320, 40).unwrap();
        assert!(c.causal);
        assert_eq!(&[19, 23, 27, 31, 35], c.tap_ids());
        assert_eq!(10240, c.tap_width());
        assert_eq!(Err(Error::NotStockDFlash2), c.require_stock());
        assert_eq!(
            Err(Error::BadDraftConfig),
            parse_with(QWEN4_FIXTURE.as_bytes(), Some(Target { layers: 40 }))
        );
        assert_eq!(
            Err(Error::UnsupportedQwen4Draft),
            parse_qwen4(QWEN4_FIXTURE.as_bytes(), Target { layers: 48 })
        );
    }

    /// Mirrors qwen4_config_test.zig:34: causal Qwen4 rejects wrong taps,
    /// noncausal attention and conflicting RoPE declarations.
    #[test]
    fn causal_qwen4_rejects_wrong_taps_noncausal_attention_and_conflicting_rope_declarations() {
        let edits = [
            (
                "19,23,27,31,35",
                "18,23,27,31,35",
                Error::UnsupportedQwen4Draft,
            ),
            ("\"is_causal\":true", "\"is_causal\":false", Error::BadDraftConfig),
            (
                "\"rope_scaling\":{\"rope_type\":\"default\"",
                "\"rope_scaling\":{\"rope_type\":\"yarn\"",
                Error::BadDraftConfig,
            ),
        ];
        for (from, to, err) in edits {
            let changed = edited(QWEN4_FIXTURE, from, to);
            assert_eq!(
                Err(err),
                parse_qwen4(changed.as_bytes(), Target { layers: 40 })
            );
        }
    }
}
