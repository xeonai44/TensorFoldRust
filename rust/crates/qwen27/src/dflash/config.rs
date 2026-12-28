//! DFlash2 is a separate GQA contract (five layers over the 27B's taps, six
//! over Ornith's eight), not the target's; z-lab's DFlash v1 and the causal
//! Qwen4 profile parse through their own checked paths.
//!
//! Port of `zig/src/families/dflash/config.zig` (482 lines), its host tests
//! and `qwen4_config_test.zig`.
//!
//! Port adaptations: serde JSON syntax/overflow failures map to
//! `BadDraftConfig` (upstream propagates the JSON parser's error names), and
//! `omit_target_layers` returns `BadDraftConfig` when the field or its comma
//! is missing instead of unwrapping. The v1/Ornith/Qwen4 device execution
//! runtime and dynamic tap-runner widths remain device gaps; legacy device
//! taps pass through `taps_usize_5`.

use serde_json::{Map, Value};

/// Why a draft config refused (upstream dflash/config.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadDraftConfig,
    UnsupportedDraftTaps,
    NotStockDFlash2,
    DraftForAnotherTarget,
    DraftTargetLayersMissing,
    UnsupportedQwen4Draft,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadDraftConfig => "bad draft config",
            Error::UnsupportedDraftTaps => "the draft taps are unsupported",
            Error::NotStockDFlash2 => "the drafter is not the stock DFlash2",
            Error::DraftForAnotherTarget => "the drafter drafts for another target",
            Error::DraftTargetLayersMissing => "the drafter names no target layers",
            Error::UnsupportedQwen4Draft => "the causal Qwen4 drafter is not the published profile",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

pub const REPOSITORY: &str = "z-lab/Qwen3.8-27B-DFlash2";
pub const MAX_TAPS: usize = 8;
/// The 27B drafter's taps (five); `tap_count` says how many of a config's
/// `taps` are in use (`config.zig:6  pub const tap_ids`).
pub const TAP_IDS: [u32; MAX_TAPS] = [5, 19, 33, 47, 61, 0, 0, 0];
/// incoai/Ornith-1.5-122B-DFlash2: six layers over Ornith-1.5-122B's 48, a
/// block of 16 (`config.zig:8  pub const flint_tap_ids` — upstream's name).
pub const FLINT_TAP_IDS: [u32; MAX_TAPS] = [5, 15, 26, 36, 46, 0, 0, 0];
/// (`config.zig:9  pub const ornith_tap_ids`).
pub const ORNITH_TAP_IDS: [u32; MAX_TAPS] = [1, 7, 14, 20, 26, 32, 39, 45];
/// incoai/Qwen3.8-Flash-Next-DFlash2 (`config.zig:10  pub const flashnext_tap_ids`).
pub const FLASHNEXT_TAP_IDS: [u32; MAX_TAPS] = [5, 15, 25, 35, 45, 0, 0, 0];

/// DFlash2 or z-lab's DFlash v1 layout (`config.zig:13  Variant`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Variant {
    #[default]
    Dflash2,
    V1,
}

/// The drafter's shape (`config.zig:14  Config`).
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
    /// v1: the layers whose `layer_types` entry is `full_attention`.
    pub full: [bool; 8],
    /// v1: positions a stream's drafter context keeps (0: window).
    pub history: u32,
}

impl Default for Config {
    fn default() -> Config {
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
            theta: 10_000_000.0,
            taps: TAP_IDS,
            tap_count: 5,
            full: [false; 8],
            history: 0,
        }
    }
}

impl Config {
    /// Positions kept: the ring's rows and the full layers' context; sliding
    /// layers see the last `window` - 1 (`config.zig:42  pub fn span`).
    #[must_use]
    pub fn span(&self) -> u32 {
        if self.variant == Variant::V1 && self.history > self.window {
            self.history
        } else {
            self.window
        }
    }

    /// Rows layer `i` attends behind its block (`config.zig:45  pub fn layerWindow`).
    #[must_use]
    pub fn layer_window(&self, i: usize) -> u32 {
        if self.full[i] { self.span() } else { self.window }
    }

    /// A ring row: v1 keeps fused, normed taps (`config.zig:49  pub fn ringWidth`).
    #[must_use]
    pub fn ring_width(&self) -> u32 {
        if self.variant == Variant::V1 { self.hidden } else { self.tap_width() }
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

    /// The taps in use (`config.zig:61  pub fn tapIds`).
    #[must_use]
    pub fn tap_ids(&self) -> &[u32] {
        &self.taps[..self.tap_count as usize]
    }

    /// The drafter's tap ids as the legacy five-id runner expects (the
    /// broader v1/Ornith runtime is a device gap).
    #[must_use]
    pub fn taps_usize_5(&self) -> [usize; 5] {
        let mut out = [0usize; 5];
        for (i, v) in out.iter_mut().enumerate() {
            *v = self.taps[i] as usize;
        }
        out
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
    /// hidden_norm and norm (`config.zig:71  pub fn tensorCount`).
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        if self.variant == Variant::V1 {
            11 * self.layers as usize + 3
        } else {
            15 * self.layers as usize + 6
        }
    }

    /// DFlash2: nine linears and two conv/selector projections; v1: seven
    /// and fc (`config.zig:75  pub fn linearCount`).
    #[must_use]
    pub fn linear_count(&self) -> usize {
        if self.variant == Variant::V1 {
            7 * self.layers as usize + 1
        } else {
            9 * self.layers as usize + 2
        }
    }

    /// Upstream: `config.zig:78  pub fn check`.
    ///
    /// # Errors
    /// [`Error::BadDraftConfig`] or [`Error::UnsupportedDraftTaps`].
    pub fn check(&self) -> Result<(), Error> {
        if self.variant == Variant::V1 {
            return self.check_v1();
        }
        for n in [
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
        ] {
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
        if self.tap_count == 0 || self.tap_count as usize > MAX_TAPS {
            return Err(Error::BadDraftConfig);
        }
        if self.target_layers == 64
            && !(self.tap_count == 5 && self.taps[..5] == TAP_IDS[..5])
        {
            return Err(Error::UnsupportedDraftTaps);
        }
        for (i, &tap) in self.taps[..self.tap_count as usize].iter().enumerate() {
            if self.taps[..i].contains(&tap) {
                return Err(Error::UnsupportedDraftTaps);
            }
        }
        for &i in &self.taps[..self.tap_count as usize] {
            if i >= self.target_layers {
                return Err(Error::BadDraftConfig);
            }
        }
        let q = self.heads.checked_mul(self.head_dim).ok_or(Error::BadDraftConfig)?;
        self.kv_heads.checked_mul(self.head_dim).ok_or(Error::BadDraftConfig)?;
        self.hidden
            .checked_mul(self.tap_count)
            .ok_or(Error::BadDraftConfig)?;
        (self.hidden / self.group)
            .checked_mul(4)
            .ok_or(Error::BadDraftConfig)?;
        if q % 64 != 0 {
            return Err(Error::BadDraftConfig);
        }
        Ok(())
    }

    /// The drafter's name in serving/startup lines (`config.zig:95  pub fn kind`).
    #[must_use]
    pub fn kind(&self) -> &'static str {
        if self.variant == Variant::V1 { "DFlash" } else { "DFlash2" }
    }

    /// A draft reads one target's taps and vocabulary
    /// (`config.zig:99  pub fn bind`).
    ///
    /// # Errors
    /// [`Error::DraftForAnotherTarget`] on width/vocabulary/tap-count mismatch.
    pub fn bind(&self, hidden: usize, vocab: usize, layers: usize) -> Result<(), Error> {
        if hidden != self.hidden as usize
            || vocab != self.vocab as usize
            || layers != self.target_layers as usize
        {
            return Err(Error::DraftForAnotherTarget);
        }
        Ok(())
    }

    /// v1 has no conv kernels and no selector (`config.zig:103  fn checkV1`).
    fn check_v1(&self) -> Result<(), Error> {
        for n in [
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
        ] {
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
            || self.tap_count as usize > MAX_TAPS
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
        for &i in self.tap_ids() {
            if i >= self.target_layers {
                return Err(Error::BadDraftConfig);
            }
        }
        for (i, &tap) in self.tap_ids().iter().enumerate() {
            if self.tap_ids()[..i].contains(&tap) {
                return Err(Error::UnsupportedDraftTaps);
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
        let q = self.heads.checked_mul(self.head_dim).ok_or(Error::BadDraftConfig)?;
        self.kv_heads.checked_mul(self.head_dim).ok_or(Error::BadDraftConfig)?;
        self.hidden
            .checked_mul(self.tap_count)
            .ok_or(Error::BadDraftConfig)?;
        if q % 64 != 0 {
            return Err(Error::BadDraftConfig);
        }
        Ok(())
    }

    /// Published Qwen, Ornith and Flint shapes admitted by the shared draft
    /// runtime (`config.zig:119  pub fn requireStock`).
    ///
    /// # Errors
    /// [`Error::NotStockDFlash2`] or [`Error::BadDraftConfig`] /
    /// [`Error::UnsupportedDraftTaps`] from [`Config::check`].
    pub fn require_stock(&self) -> Result<(), Error> {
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
            && self.tap_ids() == ORNITH_TAP_IDS.as_slice();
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
            || self.theta != 10_000_000.0
            || !(stock || ornith)
        {
            return Err(Error::NotStockDFlash2);
        }
        Ok(())
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadDraftConfig)
}

fn integer(o: &Map<String, Value>, name: &str) -> Result<u32, Error> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    let Some(i) = v.as_i64() else {
        return Err(Error::BadDraftConfig);
    };
    if i < 0 || i > u32::MAX as i64 {
        return Err(Error::BadDraftConfig);
    }
    Ok(i as u32)
}

fn number(o: &Map<String, Value>, name: &str) -> Result<f64, Error> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    let value = if let Some(i) = v.as_i64() {
        i as f64
    } else if let Some(n) = v.as_f64() {
        n
    } else {
        return Err(Error::BadDraftConfig);
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::BadDraftConfig)
    }
}

fn text(o: &Map<String, Value>, name: &str, wanted: &str) -> Result<(), Error> {
    let v = o.get(name).ok_or(Error::BadDraftConfig)?;
    if v.as_str() != Some(wanted) {
        return Err(Error::BadDraftConfig);
    }
    Ok(())
}

/// The admitted parent a drafter's config is read against
/// (`config.zig:151  pub const Target`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub layers: u32,
}

/// Match a declared layer count to the target
/// (`config.zig:153  fn targetLayers`).
fn target_layers(o: &Map<String, Value>, target: Option<Target>, nullable: bool) -> Result<u32, Error> {
    let declared = o.get("num_target_layers");
    if declared.is_none() || (nullable && declared.is_some_and(|v| v.is_null())) {
        return match target {
            Some(t) => Ok(t.layers),
            None => Err(Error::DraftTargetLayersMissing),
        };
    }
    let n = integer(o, "num_target_layers")?;
    if let Some(t) = target {
        if t.layers != n {
            return Err(Error::DraftForAnotherTarget);
        }
    }
    Ok(n)
}

/// A drafter's config read alone (`config.zig:164  pub fn parse`).
///
/// # Errors
/// The draft config's refusal.
pub fn parse(raw: &[u8]) -> Result<Config, Error> {
    parse_with(raw, None)
}

/// A drafter's config read against its admitted parent
/// (`config.zig:168  pub fn parseWith`).
///
/// # Errors
/// The draft config's refusal.
pub fn parse_with(raw: &[u8], target: Option<Target>) -> Result<Config, Error> {
    parse_profile(raw, target, false)
}

/// Read the published causal Qwen4 profile without admitting it to the stock
/// execution paths (`config.zig:173  pub fn parseQwen4`).
///
/// # Errors
/// The draft config's refusal.
pub fn parse_qwen4(raw: &[u8], target: Target) -> Result<Config, Error> {
    parse_profile(raw, Some(target), true)
}

fn parse_profile(raw: &[u8], target: Option<Target>, causal: bool) -> Result<Config, Error> {
    let p: Value = serde_json::from_slice(raw).map_err(|_| Error::BadDraftConfig)?;
    let o = object(&p)?;
    let d = object(o.get("dflash_config").ok_or(Error::BadDraftConfig)?)?;
    let architectures = o.get("architectures").ok_or(Error::BadDraftConfig)?;
    if !causal {
        if let Some(items) = architectures.as_array() {
            if items.len() == 1 && items[0].as_str() == Some("DFlashDraftModel") {
                return parse_v1(o, d, target);
            }
        }
    }
    let Some(items) = architectures.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if items.len() != 1 || items[0].as_str() != Some("DFlash2DraftModel") {
        return Err(Error::BadDraftConfig);
    }
    text(o, "model_type", "qwen3")?;
    text(o, "dtype", "bfloat16")?;
    text(o, "hidden_act", "silu")?;
    for key in ["attention_bias", "tie_word_embeddings"] {
        let v = o.get(key).ok_or(Error::BadDraftConfig)?;
        if v.as_bool() != Some(false) {
            return Err(Error::BadDraftConfig);
        }
    }
    let mask = o.get("is_causal").ok_or(Error::BadDraftConfig)?;
    if mask.as_bool() != Some(causal) {
        return Err(Error::BadDraftConfig);
    }
    let sliding = o.get("use_sliding_window").ok_or(Error::BadDraftConfig)?;
    if sliding.as_bool() != Some(true) || number(o, "attention_dropout")? != 0.0 {
        return Err(Error::BadDraftConfig);
    }
    let rope = object(o.get("rope_parameters").ok_or(Error::BadDraftConfig)?)?;
    text(rope, "rope_type", "default")?;
    if !causal {
        if let Some(v) = o.get("rope_scaling") {
            if !v.is_null() {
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
        taps: [0; MAX_TAPS],
        tap_count: 0,
        ..Config::default()
    };
    let taps = d.get("target_layer_ids").ok_or(Error::BadDraftConfig)?;
    let Some(tap_list) = taps.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if tap_list.is_empty() || tap_list.len() > MAX_TAPS {
        return Err(Error::BadDraftConfig);
    }
    c.tap_count = tap_list.len() as u32;
    for (i, v) in tap_list.iter().enumerate() {
        let Some(tap) = v.as_i64() else {
            return Err(Error::BadDraftConfig);
        };
        if !(0..=u32::MAX as i64).contains(&tap) {
            return Err(Error::BadDraftConfig);
        }
        c.taps[i] = tap as u32;
    }
    let types = o.get("layer_types").ok_or(Error::BadDraftConfig)?;
    let Some(type_list) = types.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if type_list.len() != c.layers as usize {
        return Err(Error::BadDraftConfig);
    }
    for v in type_list {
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
) -> Result<(), Error> {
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
    for key in ["has_embed_tokens", "use_gemma_norm", "attention_sink_bias"] {
        let v = o.get(key).ok_or(Error::BadDraftConfig)?;
        if v.as_bool() != Some(false) {
            return Err(Error::BadDraftConfig);
        }
    }
    let sink = d.get("attention_sink_bias").ok_or(Error::BadDraftConfig)?;
    if sink.as_bool() != Some(false) || number(d, "output_multiplier")? != 1.0 {
        return Err(Error::BadDraftConfig);
    }
    for key in ["projector_type", "attention_value_scale", "final_logit_softcapping"] {
        if !(d.get(key).ok_or(Error::BadDraftConfig)?).is_null() {
            return Err(Error::BadDraftConfig);
        }
    }
    for key in ["is_neox_style", "rope_is_neox_style"] {
        let v = o.get(key).ok_or(Error::BadDraftConfig)?;
        if v.as_bool() != Some(true) {
            return Err(Error::BadDraftConfig);
        }
    }
    if number(o, "rope_theta")? != c.theta || number(o, "partial_rotary_factor")? != 1.0 {
        return Err(Error::BadDraftConfig);
    }
    let scaling = object(o.get("rope_scaling").ok_or(Error::BadDraftConfig)?)?;
    for alias in [rope, scaling] {
        text(alias, "rope_type", "default")?;
        let fo = alias.get("use_fope").ok_or(Error::BadDraftConfig)?;
        if fo.as_bool() != Some(false)
            || number(alias, "rope_theta")? != c.theta
            || number(alias, "partial_rotary_factor")? != 1.0
        {
            return Err(Error::BadDraftConfig);
        }
    }
    Ok(())
}

/// z-lab's DFlash v1 layout (`config.zig:257  fn parseV1`).
fn parse_v1(o: &Map<String, Value>, d: &Map<String, Value>, target: Option<Target>) -> Result<Config, Error> {
    text(o, "model_type", "qwen3")?;
    text(o, "dtype", "bfloat16")?;
    text(o, "hidden_act", "silu")?;
    for key in ["attention_bias", "tie_word_embeddings"] {
        let v = o.get(key).ok_or(Error::BadDraftConfig)?;
        if v.as_bool() != Some(false) {
            return Err(Error::BadDraftConfig);
        }
    }
    // the draft attends to its whole block both ways; a config that says otherwise is not this reading
    if let Some(v) = o.get("is_causal") {
        if v.as_bool() != Some(false) {
            return Err(Error::BadDraftConfig);
        }
    }
    for key in ["conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k"] {
        if d.get(key).is_some() {
            return Err(Error::BadDraftConfig);
        }
    }
    let sliding = o.get("use_sliding_window").ok_or(Error::BadDraftConfig)?;
    if sliding.as_bool() != Some(true) || number(o, "attention_dropout")? != 0.0 {
        return Err(Error::BadDraftConfig);
    }
    let rope = object(o.get("rope_parameters").ok_or(Error::BadDraftConfig)?)?;
    text(rope, "rope_type", "default")?;
    if let Some(v) = o.get("rope_scaling") {
        if !v.is_null() {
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
    let Some(tap_list) = taps.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if tap_list.is_empty() || tap_list.len() > MAX_TAPS {
        return Err(Error::BadDraftConfig);
    }
    for (i, v) in tap_list.iter().enumerate() {
        let Some(tap) = v.as_i64() else {
            return Err(Error::BadDraftConfig);
        };
        if !(0..=u32::MAX as i64).contains(&tap) {
            return Err(Error::BadDraftConfig);
        }
        c.taps[i] = tap as u32;
    }
    c.tap_count = tap_list.len() as u32;
    if c.layers == 0 || c.layers > 8 {
        return Err(Error::BadDraftConfig);
    }
    let types = o.get("layer_types").ok_or(Error::BadDraftConfig)?;
    let Some(type_list) = types.as_array() else {
        return Err(Error::BadDraftConfig);
    };
    if type_list.len() != c.layers as usize {
        return Err(Error::BadDraftConfig);
    }
    for (i, v) in type_list.iter().enumerate() {
        let Some(name) = v.as_str() else {
            return Err(Error::BadDraftConfig);
        };
        if name == "full_attention" {
            c.full[i] = true;
        } else if name != "sliding_attention" {
            return Err(Error::BadDraftConfig);
        }
    }
    c.check()?;
    Ok(c)
}

/// `text` without its `"num_target_layers":N,` field, as a release that
/// leaves it out writes it (`config.zig:452  pub fn omitTargetLayers`).
///
/// # Errors
/// [`Error::BadDraftConfig`] when the field is absent or has no comma.
pub fn omit_target_layers(config: &str) -> Result<String, Error> {
    let at = config.find("\"num_target_layers\":").ok_or(Error::BadDraftConfig)?;
    let rest = &config[at..];
    let end = rest.find(',').ok_or(Error::BadDraftConfig)?;
    let mut out = String::with_capacity(config.len());
    out.push_str(&config[..at]);
    out.push_str(&rest[end + 1..]);
    Ok(out)
}

/// The fixture (upstream dflash/config.zig's `fixture`).
pub const FIXTURE: &str = r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":5,"vocab_size":248320,
"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":64,
"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"attention_dropout":0.0,
"use_sliding_window":true,"sliding_window":2048,"rms_norm_eps":0.000001,
"rope_parameters":{"rope_type":"default","rope_theta":10000000},
"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
"dflash_config":{"block_size":8,"mask_token_id":248070,"conv_group_size":16,"conv_kernel_size":2,
"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,19,33,47,61]}}"#;

/// z-lab/Qwen3.5-9B-DFlash's config.json, as published
/// (`config.zig:374  pub const v1_fixture`).
pub const V1_FIXTURE: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,"attention_dropout":0.0,
"auto_map":{"AutoModel":"dflash.DFlashDraftModel"},"bos_token_id":null,
"dflash_config":{"block_size":16,"mask_token_id":248077,"target_layer_ids":[1,5,9,13,17,21,25,29]},
"dtype":"bfloat16","eos_token_id":248044,"head_dim":128,"hidden_act":"silu","hidden_size":4096,
"initializer_range":0.02,"intermediate_size":12288,
"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
"max_position_embeddings":262144,"max_window_layers":6,"model_type":"qwen3","num_attention_heads":32,
"num_hidden_layers":6,"num_key_value_heads":8,"num_target_layers":32,"pad_token_id":null,"rms_norm_eps":1e-06,
"rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"sliding_window":4096,"tie_word_embeddings":false,
"transformers_version":"5.7.0","use_cache":true,"use_sliding_window":true,"vocab_size":248320}"#;

pub const FLINT_FIXTURE: &str = include_str!("../../fixtures/flint_fixture.json");

#[cfg(test)]
const QWEN4_FIXTURE: &str = r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"vocab_size":248320,"draft_vocab_size":248320,
"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"num_target_layers":null,"rms_norm_eps":1e-6,
"is_causal":true,"attention_bias":false,"tie_word_embeddings":false,"has_embed_tokens":false,
"use_gemma_norm":false,"attention_sink_bias":false,"attention_dropout":0,"is_neox_style":true,
"rope_is_neox_style":true,"use_sliding_window":true,"sliding_window":2048,"max_window_layers":5,"block_size":8,
"rope_theta":10000000,"partial_rotary_factor":1.0,
"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":1.0,"use_fope":false},
"rope_scaling":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":1.0,"use_fope":false},
"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
"dflash_config":{"num_target_layers":null,"block_size":8,"mask_token_id":248077,"attention_mode":"gqa",
"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[19,23,27,31,35],
"output_multiplier":1.0,"attention_sink_bias":false,"projector_type":null,"attention_value_scale":null,
"final_logit_softcapping":null}}"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `config.zig:292` test "stock contracts count 81 native tensors
    /// 47 eligible linears and seven mask predictions".
    #[test]
    fn stock_counts_pin() {
        let c = Config::default();
        c.require_stock().unwrap();
        assert_eq!(81, c.tensor_count());
        assert_eq!(47, c.linear_count());
        assert_eq!(7, c.depth());
    }

    /// Mirrors `config.zig:299` test "both drafters keep main's epsilon and
    /// rope theta: either changed refuses the 27B's and Ornith's".
    #[test]
    fn eps_and_theta_pin_27b_and_ornith() {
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
            c.theta = 1_000_000.0;
            assert_eq!(Err(Error::NotStockDFlash2), c.require_stock());
        }
    }

    /// Mirrors `config.zig:311` test "tap convention is fixed after decoder
    /// blocks and cannot be shifted".
    #[test]
    fn taps_cannot_shift() {
        let mut c = Config::default();
        c.taps[0] = 4;
        assert_eq!(Err(Error::UnsupportedDraftTaps), c.check());
        // a target-64 config must carry exactly the five pinned taps
        let c = Config {
            tap_count: 4,
            taps: [5, 19, 33, 47, 61, 0, 0, 0],
            ..Config::default()
        };
        assert_eq!(Err(Error::UnsupportedDraftTaps), c.check());
    }

    /// Mirrors `config.zig:316` test "block slots and finite dimensions are
    /// admitted before operators".
    #[test]
    fn block_and_finite_checks_refuse() {
        let c = Config { block: 12, ..Config::default() };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
        let c = Config { hidden: 0, ..Config::default() };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
        let c = Config { eps: f32::NAN, ..Config::default() };
        assert_eq!(Err(Error::BadDraftConfig), c.check());
    }

    /// Mirrors `config.zig:339` test "actual nested cached schema resolves the
    /// stock noncausal draft and tap order".
    #[test]
    fn fixture_parses_stock() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(Config::default(), c);
    }

    /// Mirrors `config.zig:343` test "a causal reading or changed native
    /// storage cannot silently become the default".
    #[test]
    fn causal_reading_refuses() {
        let mut p: Value = serde_json::from_str(FIXTURE).unwrap();
        p.as_object_mut()
            .unwrap()
            .insert("is_causal".to_string(), Value::Bool(true));
        let text = p.to_string();
        assert_eq!(Err(Error::BadDraftConfig), parse(text.as_bytes()));
    }

    /// Mirrors `config.zig:352` test "a draft whose rope is scaled by a
    /// rope_scaling block is refused, not read as plain rope".
    #[test]
    fn rope_scaling_block_refuses() {
        let scaled = FIXTURE.replace(
            "\"layer_types\"",
            "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0},\"layer_types\"",
        );
        assert_eq!(Err(Error::BadDraftConfig), parse(scaled.as_bytes()));
    }

    /// Mirrors `config.zig:359` test "Flint DFlash2 binds only its published
    /// target shape and post-block taps".
    #[test]
    fn flint_binds_only_published_shape() {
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
        bad.theta = 10_000_000.0;
        assert_eq!(Err(Error::NotStockDFlash2), bad.require_stock());
    }

    /// Mirrors `config.zig:386` test "a DFlash v1 config reads its own taps,
    /// layer kinds, block and window".
    #[test]
    fn v1_fixture_reads_profile() {
        let c = parse(V1_FIXTURE.as_bytes()).unwrap();
        assert_eq!(Variant::V1, c.variant);
        assert_eq!(8, c.tap_count);
        assert_eq!([1, 5, 9, 13, 17, 21, 25, 29], c.taps[..8]);
        assert_eq!(16, c.block);
        assert_eq!(15, c.depth());
        assert_eq!(248077, c.mask);
        assert_eq!(4096, c.window);
        assert_eq!(4096, c.hidden);
        assert_eq!(12288, c.intermediate);
        assert_eq!(6, c.layers);
        assert_eq!(32, c.target_layers);
        assert_eq!([false, false, false, false, false, true], c.full[..6]);
        assert_eq!(32768, c.tap_width());
        assert_eq!(0, c.rank);
        assert_eq!(16, c.topk);
    }

    /// Mirrors `config.zig:404` test "a DFlash v1 draft counts eleven tensors
    /// a layer and seven linears a layer beside fc".
    #[test]
    fn v1_counts() {
        let c = parse(V1_FIXTURE.as_bytes()).unwrap();
        assert_eq!(69, c.tensor_count());
        assert_eq!(43, c.linear_count());
    }

    /// Mirrors `config.zig:409` test "a DFlash v1 config whose taps fall past
    /// the target or repeat is refused".
    #[test]
    fn v1_bad_taps_refuse() {
        let past = V1_FIXTURE.replace("25,29]", "25,32]");
        assert_eq!(Err(Error::BadDraftConfig), parse(past.as_bytes()));
        let repeated = V1_FIXTURE.replace("25,29]", "25,25]");
        assert_eq!(Err(Error::UnsupportedDraftTaps), parse(repeated.as_bytes()));
    }

    /// Mirrors `config.zig:418` test "a DFlash v1 config that asks for a
    /// causal draft is refused".
    #[test]
    fn v1_causal_refuses() {
        let causal = V1_FIXTURE.replace(
            "\"attention_bias\":false",
            "\"attention_bias\":false,\"is_causal\":true",
        );
        assert_eq!(Err(Error::BadDraftConfig), parse(causal.as_bytes()));
    }

    /// Mirrors `config.zig:424` test "a v1 draft keeps fused ring rows and
    /// gives its full layer the whole span".
    #[test]
    fn v1_span_and_full_layer() {
        let mut c = parse(V1_FIXTURE.as_bytes()).unwrap();
        assert_eq!(4096, c.ring_width());
        assert_eq!(4096, c.span());
        c.history = 32768;
        assert_eq!(32768, c.span());
        assert_eq!(4096, c.layer_window(0));
        assert_eq!(32768, c.layer_window(5));
    }

    /// Mirrors `config.zig:433` test "DFlash2 keeps raw tap rows and its
    /// window everywhere".
    #[test]
    fn dflash2_ring_and_window() {
        let c = Config {
            history: 32768,
            ..Config::default()
        };
        assert_eq!(25600, c.ring_width());
        assert_eq!(2048, c.layer_window(0));
        assert_eq!(2048, c.span());
    }

    /// Mirrors `config.zig:440` test "the stock DFlash2 config keeps its five
    /// taps and twenty-five-thousand-wide rows".
    #[test]
    fn stock_dflash2_taps_and_rows() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(Variant::Dflash2, c.variant);
        assert_eq!(5, c.tap_count);
        assert_eq!(25600, c.tap_width());
    }

    /// Mirrors `config.zig:446` test "a v1 config names its drafter DFlash,
    /// and DFlash2 stays DFlash2".
    #[test]
    fn kind_names() {
        assert_eq!("DFlash", parse(V1_FIXTURE.as_bytes()).unwrap().kind());
        assert_eq!("DFlash2", parse(FIXTURE.as_bytes()).unwrap().kind());
    }

    /// Mirrors `config.zig:457` test "DFlash target layers: an omitted count
    /// takes the parent's and gives the explicit config's plan".
    #[test]
    fn omitted_target_layers_take_parent() {
        for (text, layers) in [
            (FIXTURE, 64u32),
            (V1_FIXTURE, 32),
            (FLINT_FIXTURE, 49),
        ] {
            let omitted = omit_target_layers(text).unwrap();
            let explicit = parse(text.as_bytes()).unwrap();
            assert_eq!(
                explicit,
                parse_with(omitted.as_bytes(), Some(Target { layers })).unwrap()
            );
            assert_eq!(explicit, parse_with(text.as_bytes(), Some(Target { layers })).unwrap());
            assert_eq!(Err(Error::DraftTargetLayersMissing), parse(omitted.as_bytes()));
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

    /// Mirrors `config.zig:470` test "DFlash target layers: a parent's count
    /// never widens the stock shapes, and taps must lie inside it".
    #[test]
    fn omitted_target_layers_never_widen_stock() {
        let omitted = omit_target_layers(FIXTURE).unwrap();
        assert_eq!(
            Err(Error::NotStockDFlash2),
            parse_with(omitted.as_bytes(), Some(Target { layers: 65 }))
        );
        assert_eq!(
            Err(Error::BadDraftConfig),
            parse_with(omitted.as_bytes(), Some(Target { layers: 48 }))
        ); // tap 61 past it
        let v1 = omit_target_layers(V1_FIXTURE).unwrap();
        assert_eq!(
            Err(Error::BadDraftConfig),
            parse_with(v1.as_bytes(), Some(Target { layers: 24 }))
        ); // taps 25 and 29 past it
        let repeated = v1.replace("[1,5,9,13,17,21,25,29]", "[1,5,9,13,17,21,25,25]");
        assert_eq!(
            Err(Error::UnsupportedDraftTaps),
            parse_with(repeated.as_bytes(), Some(Target { layers: 32 }))
        );
    }

    /// Mirrors `qwen4_config_test.zig` test "causal Qwen4 binds to 40 target
    /// layers and stays out of stock draft admission".
    #[test]
    fn causal_qwen4_binds_40_and_refuses_stock() {
        let c = parse_qwen4(QWEN4_FIXTURE.as_bytes(), Target { layers: 40 }).unwrap();
        c.bind(2048, 248320, 40).unwrap();
        assert!(c.causal);
        assert_eq!([19, 23, 27, 31, 35], c.tap_ids());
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

    /// Mirrors `qwen4_config_test.zig` test "causal Qwen4 rejects wrong taps,
    /// noncausal attention and conflicting RoPE declarations".
    #[test]
    fn causal_qwen4_rejects_edits() {
        let edits = [
            ("19,23,27,31,35", "18,23,27,31,35", Error::UnsupportedQwen4Draft),
            ("\"is_causal\":true", "\"is_causal\":false", Error::BadDraftConfig),
            (
                "\"rope_scaling\":{\"rope_type\":\"default\"",
                "\"rope_scaling\":{\"rope_type\":\"yarn\"",
                Error::BadDraftConfig,
            ),
        ];
        for (from, to, err) in edits {
            let changed = QWEN4_FIXTURE.replace(from, to);
            assert_eq!(
                Err(err),
                parse_qwen4(changed.as_bytes(), Target { layers: 40 })
            );
        }
    }
}
