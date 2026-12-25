//! Admission for LFM3-1.7B and LFM3-VL-2B MLX checkpoints; this parser does not advertise an engine.
//!
//! Port of `zig/src/families/lfm3/config.zig` (462 lines).

use std::collections::HashMap;

use serde_json::{Map, Value};
use tensorfold_core::picture;
use tensorfold_core::rope_freq;

pub const HIDDEN: usize = 2048;
pub const VOCAB: usize = 128000;
pub const LAYERS: usize = 24;
pub const INTERMEDIATE: usize = 7680;
pub const CONV_TAPS: usize = 7;
pub const QUERY_HEADS: usize = 16;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const SLIDING_WINDOW: usize = 256;
pub const EPS: f32 = 1e-5;

const VISION_LAYERS: [LayerType; 14] = [
    LayerType::Conv,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    VisionLanguage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerType {
    Conv,
    FullAttention,
    SlidingAttention,
}

impl LayerType {
    /// Keys before a row its attention reads: the sliding window, or 0 for every one
    /// (a conv layer reads none).
    #[must_use]
    pub fn window(self) -> usize {
        if self == LayerType::SlidingAttention {
            SLIDING_WINDOW
        } else {
            0
        }
    }

    fn tag(self) -> &'static str {
        match self {
            LayerType::Conv => "conv",
            LayerType::FullAttention => "full_attention",
            LayerType::SlidingAttention => "sliding_attention",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotary {
    pub theta: f32,
    pub partial: f32,
}

impl Rotary {
    /// RoPE's inverse frequencies as torch's float32 rows: 1 / theta^(2i / 128) rotated,
    /// zero past them (cos 1, sin 0).
    ///
    /// Upstream: `config.zig:29  pub fn inverseFrequencies`.
    #[must_use]
    pub fn inverse_frequencies(self) -> [f32; HEAD_DIM / 2] {
        let mut out = [0f32; HEAD_DIM / 2];
        let angles = (self.partial * HEAD_DIM as f32 / 2.0) as usize;
        rope_freq::proportional(f64::from(self.theta), HEAD_DIM, angles, &mut out);
        out
    }
}

pub const SCHEDULE: [LayerType; LAYERS] = [
    LayerType::Conv,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::SlidingAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::SlidingAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::SlidingAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::SlidingAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
    LayerType::SlidingAttention,
    LayerType::Conv,
    LayerType::FullAttention,
    LayerType::Conv,
];

/// Layers of `kind` in the admitted schedule.
/// Upstream: `config.zig:55  pub fn count`.
#[must_use]
pub fn count(kind: LayerType) -> usize {
    SCHEDULE.iter().filter(|&&t| t == kind).count()
}

/// Keys a sliding layer's ring holds when `rows` rows are written before the first of
/// them reads its window back.
#[must_use]
pub fn ring(rows: usize) -> usize {
    SLIDING_WINDOW + rows
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Width {
    pub bits: u8,
    pub group: u16,
}

/// The projections' storage: MLX affine at `quant`'s widths, ModelOpt NVFP4 (FFN) or
/// block FP8 (FFN, q/k/v/o).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    MlxAffine,
    ModeloptNvfp4,
    Fp8Block,
}

/// The width `quant` reports for a ModelOpt NVFP4 export (its FFN): 4 bits in groups of 16.
pub const NVFP4_WIDTH: Width = Width { bits: 4, group: 16 };
/// The width `quant` reports for a block FP8 export: 8 bits, one scale a 128 x 128 block.
pub const FP8_WIDTH: Width = Width { bits: 8, group: 128 };
/// The rows and inputs a block FP8 scale covers.
pub const FP8_BLOCK: usize = 128;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Quant {
    pub global: Width,
    pub modules: HashMap<String, Width>,
}

impl Quant {
    #[must_use]
    pub fn width(&self, key: &str) -> Width {
        self.modules
            .get(&canonical(key))
            .copied()
            .unwrap_or(self.global)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io,
    Picture(picture::Error),
    BadLfm3Config,
    UnsupportedLfm3Config,
    UnsupportedLfm3Geometry,
    UnsupportedLfm3LayerSchedule,
    UnsupportedLfm3Rotary,
    UnsupportedLfm3Context,
    UnsupportedLfm3Quantization,
    BadLfm3Processor,
    ImageTooSmall,
    ImageTooLarge,
    AspectRatio,
    BadLfm3ImageShape,
    BadLfm3ImageBudget,
    NonfiniteLfm3Image,
    BadLfm3ImageSpans,
    TooManyImages,
    BadLfm3PatchGrid,
    BadLfm3ConfigValue,
    UnsupportedLfm3Image,
    Lfm3ModeloptNvfp4NotOnMetal,
    Lfm3ModeloptNvfp4NotOnXpu,
    Lfm3Fp8BlockNotOnMetal,
    Lfm3Fp8BlockNotOnXpu,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Io => "Io",
            Error::Picture(_) => "Picture",
            Error::BadLfm3Config => "BadLfm3Config",
            Error::UnsupportedLfm3Config => "UnsupportedLfm3Config",
            Error::UnsupportedLfm3Geometry => "UnsupportedLfm3Geometry",
            Error::UnsupportedLfm3LayerSchedule => "UnsupportedLfm3LayerSchedule",
            Error::UnsupportedLfm3Rotary => "UnsupportedLfm3Rotary",
            Error::UnsupportedLfm3Context => "UnsupportedLfm3Context",
            Error::UnsupportedLfm3Quantization => "UnsupportedLfm3Quantization",
            Error::BadLfm3Processor => "BadLfm3Processor",
            Error::ImageTooSmall => "ImageTooSmall",
            Error::ImageTooLarge => "ImageTooLarge",
            Error::AspectRatio => "AspectRatio",
            Error::BadLfm3ImageShape => "BadLfm3ImageShape",
            Error::BadLfm3ImageBudget => "BadLfm3ImageBudget",
            Error::NonfiniteLfm3Image => "NonfiniteLfm3Image",
            Error::BadLfm3ImageSpans => "BadLfm3ImageSpans",
            Error::TooManyImages => "TooManyImages",
            Error::BadLfm3PatchGrid => "BadLfm3PatchGrid",
            Error::BadLfm3ConfigValue => "BadLfm3ConfigValue",
            Error::UnsupportedLfm3Image => "UnsupportedLfm3Image",
            Error::Lfm3ModeloptNvfp4NotOnMetal => "Lfm3ModeloptNvfp4NotOnMetal",
            Error::Lfm3ModeloptNvfp4NotOnXpu => "Lfm3ModeloptNvfp4NotOnXpu",
            Error::Lfm3Fp8BlockNotOnMetal => "Lfm3Fp8BlockNotOnMetal",
            Error::Lfm3Fp8BlockNotOnXpu => "Lfm3Fp8BlockNotOnXpu",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Picture(e) => write!(f, "{e}"),
            _ => f.write_str(self.name()),
        }
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub kind: Kind,
    pub context: usize,
    pub layer_types: [LayerType; LAYERS],
    pub full_rotary: Rotary,
    pub sliding_rotary: Rotary,
    pub scheme: Scheme,
    pub quant: Quant,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            kind: Kind::Text,
            context: 262144,
            layer_types: SCHEDULE,
            full_rotary: Rotary {
                theta: 1e6,
                partial: 0.5,
            },
            sliding_rotary: Rotary {
                theta: 1e4,
                partial: 1.0,
            },
            scheme: Scheme::MlxAffine,
            quant: Quant::default(),
        }
    }
}

impl Config {
    #[must_use]
    pub fn width(&self, key: &str) -> Width {
        self.quant.width(key)
    }

    /// `dir`'s config.json, as `parse` reads it.
    ///
    /// Upstream: `config.zig:132  Config.read`.
    pub fn load(dir: &std::path::Path) -> Result<Config> {
        let bytes = std::fs::read_to_string(dir.join("config.json")).map_err(|_| Error::Io)?;
        parse(&bytes)
    }
}

fn canonical(key: &str) -> String {
    let mut k = key;
    if let Some(stripped) = k.strip_suffix(".weight") {
        k = stripped;
    }
    for prefix in ["model.language_model.", "language_model.", "text_model.", "model."] {
        if let Some(stripped) = k.strip_prefix(prefix) {
            k = stripped;
        }
    }
    k.to_string()
}

fn projection(key: &str) -> bool {
    let k = canonical(key);
    if k == "embed_tokens" {
        return true;
    }
    let Some(tail) = k.strip_prefix("layers.") else {
        return false;
    };
    let Some(dot) = tail.find('.') else {
        return false;
    };
    let index_str = &tail[..dot];
    if dot == 0 || (dot > 1 && index_str.starts_with('0')) {
        return false;
    }
    if !index_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Ok(index) = index_str.parse::<usize>() else {
        return false;
    };
    if index >= LAYERS {
        return false;
    }
    let name = &tail[dot + 1..];
    let mixer = SCHEDULE[index];
    let names: &[&str] = if mixer == LayerType::Conv {
        &[
            "conv.in_proj",
            "conv.out_proj",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
        ]
    } else {
        &[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.gate_proj",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
        ]
    };
    names.contains(&name)
}

fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or(Error::BadLfm3Config)
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    o.get(key).ok_or(Error::BadLfm3Config)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<usize> {
    let v = field(o, key)?;
    let Some(n) = v.as_u64() else {
        return Err(Error::BadLfm3Config);
    };
    if n < 1 {
        return Err(Error::BadLfm3Config);
    }
    usize::try_from(n).map_err(|_| Error::BadLfm3Config)
}

fn string(o: &Map<String, Value>, key: &str, expected: &str) -> Result<()> {
    let v = field(o, key)?;
    let s = v.as_str().ok_or(Error::BadLfm3Config)?;
    if s != expected {
        return Err(Error::UnsupportedLfm3Config);
    }
    Ok(())
}

fn boolean(o: &Map<String, Value>, key: &str, expected: bool) -> Result<()> {
    let v = field(o, key)?;
    let b = v.as_bool().ok_or(Error::BadLfm3Config)?;
    if b != expected {
        return Err(Error::UnsupportedLfm3Config);
    }
    Ok(())
}

fn number(o: &Map<String, Value>, key: &str, expected: f64) -> Result<()> {
    let v = field(o, key)?;
    let actual = match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadLfm3Config)?,
        _ => return Err(Error::BadLfm3Config),
    };
    if actual != expected {
        return Err(Error::UnsupportedLfm3Config);
    }
    Ok(())
}

fn geometry(o: &Map<String, Value>, dims: &[(&str, usize)]) -> Result<()> {
    for &(key, want) in dims {
        if integer(o, key)? != want {
            return Err(Error::UnsupportedLfm3Geometry);
        }
    }
    Ok(())
}

fn layer_types(o: &Map<String, Value>, expected: &[LayerType]) -> Result<()> {
    let v = field(o, "layer_types")?;
    let items = v
        .as_array()
        .filter(|a| a.len() == expected.len())
        .ok_or(Error::UnsupportedLfm3LayerSchedule)?;
    for (actual, &wanted) in items.iter().zip(expected) {
        let s = actual.as_str().ok_or(Error::UnsupportedLfm3LayerSchedule)?;
        if s != wanted.tag() {
            return Err(Error::UnsupportedLfm3LayerSchedule);
        }
    }
    Ok(())
}

fn text(o: &Map<String, Value>, kind: Kind) -> Result<usize> {
    string(o, "model_type", "lfm3")?;
    geometry(
        o,
        &[
            ("hidden_size", HIDDEN),
            ("vocab_size", VOCAB),
            ("num_hidden_layers", LAYERS),
            ("intermediate_size", INTERMEDIATE),
            ("conv_L_cache", CONV_TAPS),
            ("num_attention_heads", QUERY_HEADS),
            ("num_key_value_heads", KV_HEADS),
            ("head_dim", HEAD_DIM),
            ("sliding_window", SLIDING_WINDOW),
        ],
    )?;
    boolean(o, "conv_bias", false)?;
    boolean(o, "tie_word_embeddings", true)?;
    boolean(o, "use_sandwich_norm", true)?;
    string(o, "dtype", "bfloat16")?;
    number(o, "norm_eps", 1e-5)?;
    layer_types(o, &SCHEDULE)?;
    let rope = object(field(o, "rope_parameters")?)?;
    if rope.len() != 2 {
        return Err(Error::UnsupportedLfm3Rotary);
    }
    let full = object(field(rope, "full_attention")?)?;
    let sliding = object(field(rope, "sliding_attention")?)?;
    rotary(full, 1e6, 0.5)?;
    rotary(sliding, 1e4, 1.0)?;
    let context = integer(o, "max_position_embeddings")?;
    let expected = if kind == Kind::Text { 262144 } else { 128000 };
    if context != expected {
        return Err(Error::UnsupportedLfm3Context);
    }
    Ok(context)
}

fn rotary(o: &Map<String, Value>, theta: f64, partial: f64) -> Result<()> {
    string(o, "rope_type", "default")?;
    number(o, "rope_theta", theta)?;
    if o.contains_key("partial_rotary_factor") {
        number(o, "partial_rotary_factor", partial)?;
    } else if partial != 1.0 {
        return Err(Error::UnsupportedLfm3Rotary);
    }
    for k in o.keys() {
        if k != "rope_type" && k != "rope_theta" && k != "partial_rotary_factor" {
            return Err(Error::UnsupportedLfm3Rotary);
        }
    }
    Ok(())
}

fn vision(root: &Map<String, Value>) -> Result<()> {
    boolean(root, "tie_word_embeddings", true)?;
    boolean(root, "projector_bias", true)?;
    string(root, "projector_hidden_act", "gelu")?;
    number(root, "projector_layer_norm_eps", 1e-6)?;
    geometry(
        root,
        &[
            ("downsample_factor", 2),
            ("projector_hidden_size", 4096),
            ("image_token_id", 125030),
            ("video_token_id", 125029),
            ("vision_start_token_id", 125009),
            ("vision_end_token_id", 125010),
        ],
    )?;
    let o = object(field(root, "vision_config")?)?;
    string(o, "model_type", "lfm3_vl_vision")?;
    string(o, "dtype", "bfloat16")?;
    number(o, "norm_eps", 1e-5)?;
    geometry(
        o,
        &[
            ("hidden_size", 1024),
            ("intermediate_size", 2560),
            ("num_hidden_layers", 14),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 8),
            ("in_channels", 3),
            ("conv_kernel_size", 3),
            ("patch_size", 16),
            ("spatial_merge_size", 2),
            ("temporal_patch_size", 2),
        ],
    )?;
    layer_types(o, &VISION_LAYERS)?;
    let rope = object(field(o, "rope_parameters")?)?;
    string(rope, "rope_type", "axial")?;
    number(rope, "rope_theta", 1e6)?;
    if rope.len() != 2 {
        return Err(Error::UnsupportedLfm3Rotary);
    }
    Ok(())
}

fn quant_width(o: &Map<String, Value>) -> Result<Width> {
    let bits = integer(o, "bits")?;
    let group = integer(o, "group_size")?;
    if let Some(mode) = o.get("mode") {
        let s = mode.as_str().ok_or(Error::UnsupportedLfm3Quantization)?;
        if s != "affine" {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    let w = Width {
        bits: u8::try_from(bits).map_err(|_| Error::UnsupportedLfm3Quantization)?,
        group: u16::try_from(group).map_err(|_| Error::UnsupportedLfm3Quantization)?,
    };
    width(w)?;
    Ok(w)
}

fn width(w: Width) -> Result<()> {
    if !matches!(w.bits, 4 | 6 | 8) || !matches!(w.group, 32 | 64) {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    Ok(())
}

fn quantization(value: &Value) -> Result<Quant> {
    let o = object(value)?;
    for (key, value) in o {
        if matches!(key.as_str(), "bits" | "group_size" | "mode") {
            continue;
        }
        let entry = value
            .as_object()
            .ok_or(Error::UnsupportedLfm3Quantization)?;
        if entry.len() < 2 || entry.len() > 3 {
            return Err(Error::UnsupportedLfm3Quantization);
        }
        for k in entry.keys() {
            if !matches!(k.as_str(), "bits" | "group_size" | "mode") {
                return Err(Error::UnsupportedLfm3Quantization);
            }
        }
        if !projection(key) {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    let mut q = Quant {
        global: quant_width(o)?,
        modules: HashMap::new(),
    };
    for (key, value) in o {
        let Some(entry) = value.as_object() else {
            continue;
        };
        let w = quant_width(entry)?;
        let canonical_key = canonical(key);
        if let Some(old) = q.modules.get(&canonical_key) {
            if *old != w {
                return Err(Error::UnsupportedLfm3Quantization);
            }
        }
        q.modules.insert(canonical_key, w);
    }
    Ok(q)
}

/// ModelOpt's NVFP4 text export: `true`; another quant_method: `false`; any other recipe
/// or ignore list is refused.
/// Upstream: `config.zig:289  fn modelopt`.
fn modelopt(value: &Value, kind: Kind) -> Result<bool> {
    let o = object(value)?;
    let Some(method) = o.get("quant_method") else {
        return Ok(false);
    };
    if method.as_str() != Some("modelopt") {
        return Ok(false);
    }
    if kind != Kind::Text || !named(o, "quant_algo", "NVFP4") {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    let groups = object(field(o, "config_groups")?)?;
    if groups.len() != 1 {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    let group = object(groups.values().next().ok_or(Error::UnsupportedLfm3Quantization)?)?;
    fp4(object(field(group, "weights")?)?)?;
    fp4(object(field(group, "input_activations")?)?)?;
    let targets = field(group, "targets")?;
    if targets.as_array().map(|a| a.len()) != Some(1)
        || targets.as_array().and_then(|a| a[0].as_str()) != Some("Linear")
    {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    excluded(field(o, "ignore")?)?;
    Ok(true)
}

/// The compressed-tensors block FP8 text export: `true`; another quant_method: `false`;
/// any other recipe is refused.
/// Upstream: `config.zig:307  fn compressed`.
fn compressed(value: &Value, kind: Kind) -> Result<bool> {
    let o = object(value)?;
    let Some(method) = o.get("quant_method") else {
        return Ok(false);
    };
    if method.as_str() != Some("compressed-tensors") {
        return Ok(false);
    }
    if kind != Kind::Text || !named(o, "format", "float-quantized") {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    if let Some(v) = o.get("kv_cache_scheme") {
        if !v.is_null() {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    let groups = object(field(o, "config_groups")?)?;
    if groups.len() != 1 {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    let group = object(groups.values().next().ok_or(Error::UnsupportedLfm3Quantization)?)?;
    let weights = object(field(group, "weights")?)?;
    let inputs = object(field(group, "input_activations")?)?;
    fp8(weights, false, "block")?;
    fp8(inputs, true, "group")?;
    let blocks = field(weights, "block_structure")?;
    let block_items = blocks
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or(Error::UnsupportedLfm3Quantization)?;
    for b in block_items {
        if b.as_u64() != Some(FP8_BLOCK as u64) {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    if field(inputs, "group_size")?.as_u64() != Some(FP8_BLOCK as u64) {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    if let Some(v) = group.get("output_activations") {
        if !v.is_null() {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    let targets = field(group, "targets")?;
    if targets.as_array().map(|a| a.len()) != Some(1)
        || targets.as_array().and_then(|a| a[0].as_str()) != Some("Linear")
    {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    let ignore = field(o, "ignore")?;
    let items = ignore
        .as_array()
        .filter(|a| a.len() == FP8_IGNORE.len())
        .ok_or(Error::UnsupportedLfm3Quantization)?;
    for (item, want) in items.iter().zip(FP8_IGNORE) {
        if item.as_str() != Some(want) {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    Ok(true)
}

/// The FP8 export's ignore list as published: the head, the embedding, the convs and
/// the attention gates stay bf16.
const FP8_IGNORE: [&str; 5] = [
    "lm_head",
    "model.embed_tokens",
    "re:.*\\.gate$",
    "re:.*\\.(?:conv|short_conv)\\..*",
    "re:.*\\.self_attn\\.gate_proj$",
];

/// A weights or input_activations entry: symmetric e4m3 under `strategy`, dynamic for
/// the inputs only.
fn fp8(o: &Map<String, Value>, dynamic: bool, strategy: &str) -> Result<()> {
    let d = o.get("dynamic").ok_or(Error::UnsupportedLfm3Quantization)?;
    let bits = o.get("num_bits").ok_or(Error::UnsupportedLfm3Quantization)?;
    let sym = o.get("symmetric").ok_or(Error::UnsupportedLfm3Quantization)?;
    if d.as_bool() != Some(dynamic)
        || bits.as_u64() != Some(8)
        || sym.as_bool() != Some(true)
        || !named(o, "type", "float")
        || !named(o, "strategy", strategy)
    {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    Ok(())
}

fn named(o: &Map<String, Value>, key: &str, expected: &str) -> bool {
    o.get(key).and_then(Value::as_str) == Some(expected)
}

/// A weights or input_activations entry: static FP4 (e2m1) in groups of 16.
fn fp4(o: &Map<String, Value>) -> Result<()> {
    let dynamic = o.get("dynamic").ok_or(Error::UnsupportedLfm3Quantization)?;
    let bits = o.get("num_bits").ok_or(Error::UnsupportedLfm3Quantization)?;
    let group = o.get("group_size").ok_or(Error::UnsupportedLfm3Quantization)?;
    if dynamic.as_bool() != Some(false)
        || bits.as_u64() != Some(4)
        || group.as_u64() != Some(16)
        || !named(o, "type", "float")
    {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    Ok(())
}

/// The ignore list as the export writes it: the head, the embedding and every layer's
/// mixer (conv* or self_attn*).
fn excluded(value: &Value) -> Result<()> {
    let items = value
        .as_array()
        .filter(|a| a.len() == LAYERS + 2)
        .ok_or(Error::UnsupportedLfm3Quantization)?;
    let mut seen = [false; LAYERS + 2];
    for item in items {
        let name = item.as_str().ok_or(Error::UnsupportedLfm3Quantization)?;
        let at = ignored_at(name).ok_or(Error::UnsupportedLfm3Quantization)?;
        if seen[at] {
            return Err(Error::UnsupportedLfm3Quantization);
        }
        seen[at] = true;
    }
    Ok(())
}

/// Where an ignore entry sits: 0 the head, 1 the embedding, 2 + i layer i's mixer;
/// `None` for any other name.
fn ignored_at(name: &str) -> Option<usize> {
    if name == "lm_head" {
        return Some(0);
    }
    if name == "model.embed_tokens" {
        return Some(1);
    }
    let prefix = "model.layers.";
    let tail = name.strip_prefix(prefix)?;
    let dot = tail.find('.')?;
    let index_str = &tail[..dot];
    if dot == 0 || (dot > 1 && index_str.starts_with('0')) {
        return None;
    }
    let index: usize = index_str.parse().ok()?;
    if index >= LAYERS {
        return None;
    }
    let mixer = if SCHEDULE[index] == LayerType::Conv {
        "conv*"
    } else {
        "self_attn*"
    };
    if &tail[dot + 1..] == mixer {
        Some(2 + index)
    } else {
        None
    }
}

fn equal_quant(a: &Quant, b: &Quant) -> bool {
    a.global == b.global && a.modules == b.modules
}

/// The backends a decoder of this admission runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Metal,
    Cuda,
    Xpu,
}

/// Whether `backend` serves this scheme: NVFP4 and block FP8 are CUDA's only, Metal and
/// XPU refuse them by name.
///
/// Upstream: `config.zig:411  pub fn servedOn`.
pub fn served_on(config: &Config, backend: Backend) -> Result<()> {
    match config.scheme {
        Scheme::MlxAffine => Ok(()),
        Scheme::ModeloptNvfp4 => match backend {
            Backend::Cuda => Ok(()),
            Backend::Metal => Err(Error::Lfm3ModeloptNvfp4NotOnMetal),
            Backend::Xpu => Err(Error::Lfm3ModeloptNvfp4NotOnXpu),
        },
        Scheme::Fp8Block => match backend {
            Backend::Cuda => Ok(()),
            Backend::Metal => Err(Error::Lfm3Fp8BlockNotOnMetal),
            Backend::Xpu => Err(Error::Lfm3Fp8BlockNotOnXpu),
        },
    }
}

/// A refusal of `servedOn` worded for the server's problem line; `None` for any other error.
/// Upstream: `config.zig:425  pub fn servedProblem`.
#[must_use]
pub fn served_problem(err: Error) -> Option<&'static str> {
    match err {
        Error::Lfm3ModeloptNvfp4NotOnMetal => Some(
            "Lfm3ModeloptNvfp4NotOnMetal: LFM3's ModelOpt NVFP4 export is served on CUDA; Metal serves LFM3's MLX affine exports (4, 6 or 8 bits)",
        ),
        Error::Lfm3ModeloptNvfp4NotOnXpu => Some(
            "Lfm3ModeloptNvfp4NotOnXpu: LFM3's ModelOpt NVFP4 export is served on CUDA; the Intel GPU engine reads LFM3 in MLX affine 4-bit, group 64",
        ),
        Error::Lfm3Fp8BlockNotOnMetal => Some(
            "Lfm3Fp8BlockNotOnMetal: LFM3's block FP8 export is served on CUDA; Metal serves LFM3's MLX affine exports (4, 6 or 8 bits)",
        ),
        Error::Lfm3Fp8BlockNotOnXpu => Some(
            "Lfm3Fp8BlockNotOnXpu: LFM3's block FP8 export is served on CUDA; the Intel GPU engine reads LFM3 in MLX affine 4-bit, group 64",
        ),
        _ => None,
    }
}

/// Upstream: `config.zig:441  pub fn parse`.
pub fn parse(json_text: &str) -> Result<Config> {
    let doc: Value = serde_json::from_str(json_text).map_err(|_| Error::BadLfm3Config)?;
    let root = object(&doc)?;
    let tag = field(root, "model_type")?;
    let tag = tag.as_str().ok_or(Error::BadLfm3Config)?;
    let kind = match tag {
        "lfm3" => Kind::Text,
        "lfm3_vl" => Kind::VisionLanguage,
        _ => return Err(Error::UnsupportedLfm3Config),
    };
    let language = if kind == Kind::Text {
        root
    } else {
        object(field(root, "text_config")?)?
    };
    let context = text(language, kind)?;
    if kind == Kind::VisionLanguage {
        vision(root)?;
    }
    let has_quantization = root.contains_key("quantization");
    if !has_quantization {
        if let Some(qc) = root.get("quantization_config") {
            if modelopt(qc, kind)? {
                return Ok(Config {
                    kind,
                    context,
                    scheme: Scheme::ModeloptNvfp4,
                    quant: Quant {
                        global: NVFP4_WIDTH,
                        modules: HashMap::new(),
                    },
                    ..Config::default()
                });
            }
        }
    }
    if !has_quantization {
        if let Some(qc) = root.get("quantization_config") {
            if compressed(qc, kind)? {
                return Ok(Config {
                    kind,
                    context,
                    scheme: Scheme::Fp8Block,
                    quant: Quant {
                        global: FP8_WIDTH,
                        modules: HashMap::new(),
                    },
                    ..Config::default()
                });
            }
        }
    }
    let quant_value = root
        .get("quantization")
        .or_else(|| root.get("quantization_config"))
        .ok_or(Error::UnsupportedLfm3Quantization)?;
    let q = quantization(quant_value)?;
    if let Some(other) = root.get("quantization_config") {
        if !equal_quant(&q, &quantization(other)?) {
            return Err(Error::UnsupportedLfm3Quantization);
        }
    }
    Ok(Config {
        kind,
        context,
        quant: q,
        ..Config::default()
    })
}

/// The text config fixture as published (`config_test.zig`'s `text`).
pub const TEXT: &str = include_str!("../fixtures/text.json");
/// The VL config fixture as published (`config_test.zig`'s `vl`).
pub const VL: &str = include_str!("../fixtures/vl.json");
/// LiquidAI/LFM3-1.7B-NVFP4 (b30025bb)'s config.json as published.
pub const NVFP4: &str = include_str!("../fixtures/nvfp4.json");
/// LiquidAI/LFM3-1.7B-FP8 (243955da)'s config.json as published.
pub const FP8: &str = include_str!("../fixtures/fp8.json");

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors config_test.zig:9 "the rotary table is transformers' fp32 words,
    /// 0 past the partial angles".
    #[test]
    fn the_rotary_table_is_transformers_fp32_words_zero_past_partial() {
        let cases = [Rotary { theta: 1e6, partial: 0.5 }, Rotary { theta: 1e4, partial: 1.0 }];
        for r in cases {
            let out = r.inverse_frequencies();
            let angles = (r.partial * 128.0 / 2.0) as usize;
            for (i, &v) in out.iter().enumerate() {
                let want = if i >= angles {
                    0.0f32
                } else {
                    let e: f32 = (2 * i) as f32 / 128.0;
                    let p = f64::from(r.theta).powf(f64::from(e)) as f32;
                    1.0 / p
                };
                assert_eq!(v.to_bits(), want.to_bits());
            }
        }
    }

    /// Mirrors config_test.zig:37 "text and VL preserve their distinct context and
    /// actual mixed embedding width".
    #[test]
    fn text_and_vl_preserve_context_and_mixed_embedding_width() {
        let t = parse(TEXT).unwrap();
        let v = parse(VL).unwrap();
        assert_eq!(t.kind, Kind::Text);
        assert_eq!(v.kind, Kind::VisionLanguage);
        assert_eq!(t.context, 262144);
        assert_eq!(v.context, 128000);
        assert_eq!(t.width("model.embed_tokens"), Width { bits: 4, group: 64 });
        assert_eq!(
            v.width("model.embed_tokens.weight"),
            Width { bits: 8, group: 32 }
        );
        assert_eq!(
            v.width("layers.0.conv.in_proj"),
            Width { bits: 4, group: 32 }
        );
        assert_eq!(t.layer_types[4], LayerType::SlidingAttention);
        assert_eq!(t.full_rotary.partial, 0.5);
        assert_eq!(t.sliding_rotary.partial, 1.0);
    }

    /// Mirrors config_test.zig:53 "RoPE: both settings' inverse frequencies bit for bit
    /// torch 2.14's float32 rows, zero past the rotated pairs".
    #[test]
    fn rope_inverse_frequencies_are_bit_for_bit_torch_rows() {
        let full: [u32; 32] = [
            0x3f800000, 0x3f4e4bad, 0x3f263de0, 0x3f05f6ef, 0x3ed7e89b, 0x3eadfcff, 0x3e8c3504, 0x3e61f835,
            0x3e361887, 0x3e12bd91, 0x3dec7fd6, 0x3dbe94c6, 0x3d99940d, 0x3d778513, 0x3d47763f, 0x3d20bc1d,
            0x3d0186e3, 0x3cd0c1a8, 0x3ca8398b, 0x3c879008, 0x3c5a7bf2, 0x3c301052, 0x3c0de12d, 0x3be4aa46,
            0x3bb8449c, 0x3b947dae, 0x3b6f520e, 0x3b40dac5, 0x3b1b690d, 0x3afa78f0, 0x3ac9d75c, 0x3aa2a6f7,
        ];
        let sliding: [u32; 64] = [
            0x3f800000, 0x3f5dafd7, 0x3f3ff911, 0x3f263de0, 0x3f0ff59a, 0x3ef953cf, 0x3ed7e89b, 0x3ebaf81b,
            0x3ea1e89b, 0x3e8c3504, 0x3e72d423, 0x3e5247ed, 0x3e361887, 0x3e1db040, 0x3e088d77, 0x3dec7fd6,
            0x3dcccccd, 0x3db15978, 0x3d99940d, 0x3d84fe4d, 0x3d6655c2, 0x3d47763f, 0x3d2cba15, 0x3d159348,
            0x3d0186e3, 0x3ce054d2, 0x3cc2434f, 0x3ca8398b, 0x3c91ad39, 0x3c7c4d33, 0x3c5a7bf2, 0x3c3d3311,
            0x3c23d70a, 0x3c0de12d, 0x3bf5b9b0, 0x3bd4ca15, 0x3bb8449c, 0x3b9f91cc, 0x3b8a2e77, 0x3b6f520e,
            0x3b4f3e38, 0x3b33770f, 0x3b1b690d, 0x3b06946f, 0x3ae91528, 0x3ac9d75c, 0x3aaec98e, 0x3a975c0e,
            0x3a83126f, 0x3a6301e2, 0x3a44948c, 0x3a2a3b44, 0x3a136a16, 0x39ff4fac, 0x39dd1725, 0x39bf74d7,
            0x39a5cb60, 0x398f9272, 0x3978a815, 0x395753e4, 0x393a7753, 0x39217916, 0x390bd472, 0x38f22ce2,
        ];
        let f = (Rotary { theta: 1e6, partial: 0.5 }).inverse_frequencies();
        let s = (Rotary { theta: 1e4, partial: 1.0 }).inverse_frequencies();
        for (&want, &v) in full.iter().zip(&f[..32]) {
            assert_eq!(want, v.to_bits());
        }
        for &v in &f[32..] {
            assert_eq!(v.to_bits(), 0);
        }
        for (&want, &v) in sliding.iter().zip(&s) {
            assert_eq!(want, v.to_bits());
        }
    }

    /// Mirrors config_test.zig:84 "the schedule: 13 conv, 6 full and 5 sliding layers".
    #[test]
    fn schedule_counts_and_rings() {
        assert_eq!(count(LayerType::Conv), 13);
        assert_eq!(count(LayerType::FullAttention), 6);
        assert_eq!(count(LayerType::SlidingAttention), 5);
        assert_eq!(LayerType::SlidingAttention.window(), 256);
        assert_eq!(LayerType::FullAttention.window(), 0);
        assert_eq!(LayerType::Conv.window(), 0);
        assert_eq!(ring(16), 256 + 16);
        assert_eq!(ring(1024), 1280);
    }

    /// Mirrors config_test.zig:96 "6 and 8 bit affine variants use the same config parser".
    #[test]
    fn six_and_eight_bit_affine_variants_share_the_parser() {
        for bits in ["6", "8"] {
            let bytes = TEXT.replace("\"bits\": 4", &format!("\"bits\": {bits}"));
            let config = parse(&bytes).unwrap();
            assert_eq!(config.quant.global.bits, bits.parse::<u8>().unwrap());
        }
    }

    /// Mirrors config_test.zig:105 "attention output and gate projections honor module
    /// widths and reject out_proj".
    #[test]
    fn attention_output_and_gate_projection_widths() {
        for name in ["o_proj", "gate_proj"] {
            let replacement = format!("\"language_model.model.layers.2.self_attn.{name}\": {{");
            let bytes = VL.replace(
                "\"language_model.model.embed_tokens\": {",
                &replacement,
            );
            let config = parse(&bytes).unwrap();
            assert_eq!(
                config.width(&format!("model.layers.2.self_attn.{name}")),
                Width { bits: 8, group: 32 }
            );
            assert_eq!(
                config.width(&format!("model.layers.6.self_attn.{name}")),
                Width { bits: 4, group: 32 }
            );
        }
        let bad = VL.replace(
            "\"language_model.model.embed_tokens\": {",
            "\"language_model.model.layers.2.self_attn.out_proj\": {",
        );
        assert_eq!(parse(&bad), Err(Error::UnsupportedLfm3Quantization));
    }

    /// Mirrors config_test.zig:120 "layer override indices must use canonical decimal spelling".
    #[test]
    fn layer_override_indices_need_canonical_decimal_spelling() {
        for index in ["02", "+2", "00", "-2", ""] {
            let replacement =
                format!("\"language_model.model.layers.{index}.self_attn.gate_proj\": {{");
            let bytes = VL.replace(
                "\"language_model.model.embed_tokens\": {",
                &replacement,
            );
            assert_eq!(parse(&bytes), Err(Error::UnsupportedLfm3Quantization));
        }
        let bytes = VL.replace(
            "\"language_model.model.embed_tokens\": {",
            "\"language_model.model.layers.0.conv.in_proj\": {",
        );
        let config = parse(&bytes).unwrap();
        assert_eq!(
            config.width("layers.0.conv.in_proj"),
            Width { bits: 8, group: 32 }
        );
    }

    /// Mirrors config_test.zig:132 "geometry, mixer schedule, rotary, sandwich and
    /// unsupported quantization fail admission".
    #[test]
    fn geometry_schedule_rotary_and_quantization_refusals() {
        let cases: [(&str, &str, Error); 8] = [
            ("\"hidden_size\": 2048", "\"hidden_size\": 1024", Error::UnsupportedLfm3Geometry),
            ("\"conv_L_cache\": 7", "\"conv_L_cache\": 3", Error::UnsupportedLfm3Geometry),
            ("\"sliding_attention\",", "\"full_attention\",", Error::UnsupportedLfm3LayerSchedule),
            ("\"partial_rotary_factor\": 0.5", "\"partial_rotary_factor\": 1.0", Error::UnsupportedLfm3Config),
            ("\"use_sandwich_norm\": true", "\"use_sandwich_norm\": false", Error::UnsupportedLfm3Config),
            ("\"bits\": 4", "\"bits\": 5", Error::UnsupportedLfm3Quantization),
            ("\"group_size\": 64", "\"group_size\": 128", Error::UnsupportedLfm3Quantization),
            ("\"max_position_embeddings\": 262144", "\"max_position_embeddings\": 128000", Error::UnsupportedLfm3Context),
        ];
        for (from, to, want) in cases {
            let bytes = TEXT.replace(from, to);
            assert_eq!(parse(&bytes), Err(want), "{from} -> {to}");
        }
    }

    /// Mirrors config_test.zig:149 "quantization declarations must agree and reject
    /// malformed or unknown overrides".
    #[test]
    fn quantization_declarations_must_agree_and_refuse_malformed_overrides() {
        let mismatch = VL.replace(
            "\"quantization_config\": {\n    \"group_size\": 32",
            "\"quantization_config\": {\n    \"group_size\": 64",
        );
        assert_eq!(parse(&mismatch), Err(Error::UnsupportedLfm3Quantization));
        for (from, to) in [
            ("\"language_model.model.embed_tokens\": {", "\"unknown_module\": {"),
            (
                "\"language_model.model.embed_tokens\": {",
                "\"language_model.model.layers.99.conv.in_proj\": {",
            ),
            ("\"mode\": \"affine\"", "\"mode\": \"mxfp4\""),
        ] {
            let bytes = VL.replace(from, to);
            assert!(parse(&bytes).is_err(), "{from} -> {to}");
        }
    }

    /// Mirrors config_test.zig:169 "VL projector and vision geometry are not silently
    /// accepted as the known model".
    #[test]
    fn vl_projector_and_vision_geometry_are_checked() {
        let bytes = VL.replace("\"patch_size\": 16", "\"patch_size\": 14");
        assert_eq!(parse(&bytes), Err(Error::UnsupportedLfm3Geometry));
    }

    /// Mirrors config_test.zig:175 "malformed JSON fails without retaining allocations"
    /// (upstream expects the JSON parser's UnexpectedEndOfInput; the Rust port reports
    /// its own BadLfm3Config).
    #[test]
    fn malformed_json_is_refused() {
        assert_eq!(parse("{"), Err(Error::BadLfm3Config));
    }

    /// Mirrors config_test.zig:179 "the ModelOpt NVFP4 export parses as its own scheme".
    #[test]
    fn modelopt_nvfp4_export_parses_as_its_own_scheme() {
        let config = parse(NVFP4).unwrap();
        assert_eq!(config.scheme, Scheme::ModeloptNvfp4);
        assert_eq!(
            config.width("model.layers.0.feed_forward.w1"),
            NVFP4_WIDTH
        );
        assert_eq!(config.context, 262144);
        let mlx = parse(TEXT).unwrap();
        assert_eq!(mlx.scheme, Scheme::MlxAffine);
    }

    /// Mirrors config_test.zig:189 "Metal and XPU refuse the ModelOpt NVFP4 export by name".
    #[test]
    fn backend_refusals_word_nvfp4_and_mlx_schemes() {
        let config = parse(NVFP4).unwrap();
        assert_eq!(
            served_on(&config, Backend::Metal),
            Err(Error::Lfm3ModeloptNvfp4NotOnMetal)
        );
        assert_eq!(
            served_on(&config, Backend::Xpu),
            Err(Error::Lfm3ModeloptNvfp4NotOnXpu)
        );
        served_on(&config, Backend::Cuda).unwrap();
        for e in [
            Error::Lfm3ModeloptNvfp4NotOnMetal,
            Error::Lfm3ModeloptNvfp4NotOnXpu,
        ] {
            let text = served_problem(e).unwrap();
            assert!(text.starts_with(e.name()));
        }
        assert!(served_problem(Error::Io).is_none());
        let mlx = parse(TEXT).unwrap();
        for b in [Backend::Metal, Backend::Cuda, Backend::Xpu] {
            served_on(&mlx, b).unwrap();
        }
    }

    /// Mirrors config_test.zig:202 "an NVFP4 export with another recipe, a missing or
    /// extra exclusion, or dynamic inputs is refused".
    #[test]
    fn nvfp4_recipe_and_exclusion_refusals() {
        let edits: [(&str, &str); 8] = [
            ("\"quant_algo\": \"NVFP4\"", "\"quant_algo\": \"FP8\""),
            ("\"model.layers.9.conv*\"", "\"model.layers.9.self_attn*\""),
            (
                "      \"model.layers.9.conv*\"\n",
                "      \"model.layers.9.conv*\",\n      \"model.layers.9.feed_forward*\"\n",
            ),
            ("      \"model.layers.8.self_attn*\",\n", "") ,
            ("\"model.layers.10.self_attn*\"", "\"model.layers.2.self_attn*\""),
            ("\"dynamic\": false", "\"dynamic\": true"),
            ("\"group_size\": 16", "\"group_size\": 32"),
            ("\"Linear\"", "\"Conv1d\""),
        ];
        for (from, to) in edits {
            let bytes = NVFP4.replace(from, to);
            assert_ne!(bytes, NVFP4);
            assert_eq!(parse(&bytes), Err(Error::UnsupportedLfm3Quantization), "{from}");
        }
    }

    /// Mirrors config_fp8_test.zig:5 "the block FP8 export parses as its own scheme".
    #[test]
    fn block_fp8_export_parses_as_its_own_scheme() {
        let config = parse(FP8).unwrap();
        assert_eq!(config.scheme, Scheme::Fp8Block);
        assert_eq!(config.width("model.layers.2.self_attn.q_proj"), FP8_WIDTH);
        assert_eq!(config.context, 262144);
        assert_eq!(
            served_on(&config, Backend::Metal),
            Err(Error::Lfm3Fp8BlockNotOnMetal)
        );
        assert_eq!(
            served_on(&config, Backend::Xpu),
            Err(Error::Lfm3Fp8BlockNotOnXpu)
        );
        served_on(&config, Backend::Cuda).unwrap();
    }

    /// Mirrors config_fp8_test.zig:20 "an FP8 export with another block, static inputs,
    /// an extra ignore or a kv-cache scheme is refused".
    #[test]
    fn fp8_recipe_refusals() {
        let edits: [(&str, &str); 8] = [
            ("128,\n            128\n", "64,\n            128\n"),
            ("\"dynamic\": true", "\"dynamic\": false"),
            ("\"strategy\": \"block\"", "\"strategy\": \"channel\""),
            ("\"group_size\": 128", "\"group_size\": 64"),
            ("\"lm_head\",", "\"lm_head\",\n      \"re:.*mlp.*\","),
            ("\"kv_cache_scheme\": null", "\"kv_cache_scheme\": {}"),
            (
                "\"format\": \"float-quantized\",\n    \"global",
                "\"format\": \"pack-quantized\",\n    \"global",
            ),
            ("\"Linear\"", "\"Conv1d\""),
        ];
        for (from, to) in edits {
            let bytes = FP8.replace(from, to);
            assert_ne!(bytes, FP8);
            assert_eq!(parse(&bytes), Err(Error::UnsupportedLfm3Quantization), "{from}");
        }
    }
}
