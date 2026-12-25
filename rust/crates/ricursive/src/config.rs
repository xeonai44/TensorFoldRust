//! Ricursive (model_type ricursive, Ripple-65B) admission: sliding and global
//! attention, gated, with value residuals.
//!
//! Port of `zig/src/families/ricursive/config.zig` (398 lines).

use serde_json::{Map, Value};

pub const HEAD_DIM: usize = 128;
pub const MAX_LAYERS: usize = 128;
pub const MAX_EOS: usize = 4;
/// Query heads a key head at most: a decode attention threadgroup holds a simdgroup each.
pub const MAX_GROUP: usize = 32;
/// The longest context taken; a longer one is refused by name until a run at that length qualifies it.
pub const MAX_CONTEXT: usize = 262_144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadRicursiveConfig,
    BadRicursiveEos,
    UnsupportedRicursiveGeometry,
    UnsupportedRicursiveRotary,
    UnsupportedRicursivePrecision,
    UnmeasuredRicursiveBitrate,
    UnqualifiedRicursiveCheckpoint,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ConfigError {}

/// A checkpoint checked on the device, by the geometry its config names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qualified {
    pub name: &'static str,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub window: usize,
    pub theta: f64,
}

/// The checkpoints the family serves; another `ricursive` checkpoint is
/// refused until it has been checked the same way.
pub const QUALIFIED: [Qualified; 1] = [Qualified {
    name: "Ripple-65B-Preview",
    hidden: 5120,
    intermediate: 40960,
    layers: 80,
    heads: 80,
    kv_heads: 8,
    vocab: 100352,
    window: 1024,
    theta: 10000.0,
}];

/// Attention's score scale, 1 / sqrt(head_dim).
///
/// Upstream: `config.zig:45  pub fn headScale`.
#[must_use]
pub fn head_scale() -> f32 {
    1.0 / (HEAD_DIM as f32).sqrt()
}

/// torch's bf16 sigmoid of a bf16 scalar: fp32 1 / (1 + exp(-x)), rounded to
/// bf16 (to nearest, ties to even).
///
/// Upstream: `config.zig:49  pub fn blendOf`.
#[must_use]
pub fn blend_of(lambda: u16) -> f32 {
    let x = f32::from_bits(u32::from(lambda) << 16);
    let s: f32 = 1.0 / (1.0 + (-x).exp());
    let bits = s.to_bits();
    let rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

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
    /// Keys a sliding layer's row sees: itself and the window - 1 before it.
    pub window: usize,
    /// The embeddings' scale, as the model multiplies its bf16 rows (fp32 opmath).
    pub embed_scale: f32,
    /// The FFN's clamp: gate at most this, up within plus or minus it.
    pub clamp: f32,
    pub context: usize,
    /// The MLP's projections are the publisher's NVFP4 (ModelOpt: E2M1 in blocks
    /// of 16, E4M3 scales, an fp32 global).
    pub fp4_mlp: bool,
    /// An ExLlamaV3 pack (quant_method exl3): every projection and the head as
    /// EXL3 trellises, the rest bf16.
    pub exl3: bool,
    /// A global layer: full attention without RoPE; the others slide with RoPE.
    pub global: [bool; MAX_LAYERS],
    pub eos: [u32; MAX_EOS],
    pub eos_count: usize,
}

impl Config {
    /// Metal serves the bf16 and NVFP4 releases only: an EXL3 pack is refused by
    /// name, as other quantizations are.
    ///
    /// Upstream: `config.zig:101  pub fn metal`.
    ///
    /// # Errors
    /// [`ConfigError::UnsupportedRicursivePrecision`] for an EXL3 pack.
    pub fn metal(&self) -> Result<(), ConfigError> {
        if self.exl3 {
            return Err(ConfigError::UnsupportedRicursivePrecision);
        }
        Ok(())
    }

    /// The qualified checkpoint this config names.
    ///
    /// Upstream: `config.zig:116  pub fn qualification`.
    ///
    /// # Errors
    /// [`ConfigError::UnqualifiedRicursiveCheckpoint`].
    pub fn qualification(&self) -> Result<&'static Qualified, ConfigError> {
        for q in &QUALIFIED {
            if self.hidden == q.hidden
                && self.intermediate == q.intermediate
                && self.layers == q.layers
                && self.heads == q.heads
                && self.kv_heads == q.kv_heads
                && self.vocab == q.vocab
                && self.window == q.window
                && self.theta == q.theta
                && self.fifth_global()
            {
                return Ok(q);
            }
        }
        Err(ConfigError::UnqualifiedRicursiveCheckpoint)
    }

    /// The release's layer kinds: every fifth layer global, the others sliding.
    fn fifth_global(&self) -> bool {
        for (i, &g) in self.global[..self.layers].iter().enumerate() {
            if g != (i % 5 == 4) {
                return false;
            }
        }
        true
    }

    /// Upstream: `config.zig:131  queryWidth`.
    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * HEAD_DIM
    }

    /// Upstream: `config.zig:135  kvWidth`.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// The q, k and v projections' outputs side by side in a row.
    ///
    /// Upstream: `config.zig:140  qkvWidth`.
    #[must_use]
    pub fn qkv_width(&self) -> usize {
        self.query_width() + 2 * self.kv_width()
    }

    /// Query heads a key head.
    ///
    /// Upstream: `config.zig:145  group`.
    #[must_use]
    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }

    /// 1 / sqrt(head_dim), the attention scale.
    #[must_use]
    pub fn scale(&self) -> f32 {
        head_scale()
    }

    /// Global layers: every position's keys kept.
    ///
    /// Upstream: `config.zig:155  globals`.
    #[must_use]
    pub fn globals(&self) -> usize {
        self.global[..self.layers].iter().filter(|&&g| g).count()
    }

    /// Upstream: `config.zig:162  isEos`.
    #[must_use]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    /// RoPE inverse frequencies `[head_dim / 2]` as the release makes them:
    /// 1 / theta^(2i / head_dim), both steps fp32.
    ///
    /// Upstream: `config.zig:169  inverseFrequencies`.
    #[must_use]
    pub fn inverse_frequencies(&self) -> Vec<f32> {
        let mut out = vec![0f32; HEAD_DIM / 2];
        for (i, f) in out.iter_mut().enumerate() {
            let e = (2 * i) as f64 / HEAD_DIM as f64;
            let p = self.theta.powf(e) as f32; // powf, correctly rounded
            *f = 1.0 / p;
        }
        out
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>, ConfigError> {
    v.as_object().ok_or(ConfigError::BadRicursiveConfig)
}

fn number(v: &Value) -> Result<f64, ConfigError> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(ConfigError::BadRicursiveConfig),
        _ => Err(ConfigError::BadRicursiveConfig),
    }
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<i64, ConfigError> {
    match o.get(key) {
        Some(Value::Number(n)) => n.as_i64().ok_or(ConfigError::BadRicursiveConfig),
        _ => Err(ConfigError::BadRicursiveConfig),
    }
}

fn is_string(v: Option<&Value>, expected: &str) -> bool {
    v.and_then(Value::as_str) == Some(expected)
}

fn is_bool(o: &Map<String, Value>, key: &str, want: bool) -> bool {
    o.get(key).and_then(Value::as_bool) == Some(want)
}

fn size(o: &Map<String, Value>, key: &str) -> Result<usize, ConfigError> {
    let v = integer(o, key)?;
    if v > 0 {
        Ok(v as usize)
    } else {
        Err(ConfigError::UnsupportedRicursiveGeometry)
    }
}

fn eos_ids(v: &Value, c: &mut Config) -> Result<(), ConfigError> {
    match v {
        Value::Number(n) => {
            let Some(i) = n.as_i64() else {
                return Err(ConfigError::BadRicursiveEos);
            };
            if i < 0 || i as usize >= c.vocab || c.eos_count == c.eos.len() {
                return Err(ConfigError::BadRicursiveEos);
            }
            c.eos[c.eos_count] = i as u32;
            c.eos_count += 1;
        }
        Value::Array(a) => {
            for x in a {
                eos_ids(x, c)?;
            }
        }
        _ => return Err(ConfigError::BadRicursiveEos),
    }
    Ok(())
}

/// layer_types and hybrid_layer_pattern (1 sliding, 0 global) name the same
/// layers, one a layer.
fn layer_kinds(root: &Map<String, Value>, c: &mut Config) -> Result<(), ConfigError> {
    let types = match root.get("layer_types") {
        Some(Value::Array(a)) => a,
        _ => return Err(ConfigError::BadRicursiveConfig),
    };
    let pattern = match root.get("hybrid_layer_pattern") {
        Some(Value::Array(a)) => a,
        _ => return Err(ConfigError::BadRicursiveConfig),
    };
    if types.len() != c.layers || pattern.len() != c.layers {
        return Err(ConfigError::UnsupportedRicursiveGeometry);
    }
    for i in 0..c.layers {
        let t = &types[i];
        let global = is_string(Some(t), "full_attention");
        if !global && !is_string(Some(t), "sliding_attention") {
            return Err(ConfigError::UnsupportedRicursiveGeometry);
        }
        let Some(p) = pattern[i].as_i64() else {
            return Err(ConfigError::UnsupportedRicursiveGeometry);
        };
        if p != i64::from(!global) {
            return Err(ConfigError::UnsupportedRicursiveGeometry);
        }
        c.global[i] = global;
    }
    Ok(())
}

/// An ExLlamaV3 pack's quantization_config: the measured pack only, 5.0 bits a
/// weight with an 8-bit head.
fn exl3_pack(q: &Value) -> Result<bool, ConfigError> {
    let Some(o) = q.as_object() else { return Ok(false) };
    if !is_string(o.get("quant_method"), "exl3") {
        return Ok(false);
    }
    let bits = number(o.get("bits").ok_or(ConfigError::UnmeasuredRicursiveBitrate)?)
        .map_err(|_| ConfigError::UnmeasuredRicursiveBitrate)?;
    let head = number(
        o.get("head_bits")
            .ok_or(ConfigError::UnmeasuredRicursiveBitrate)?,
    )
    .map_err(|_| ConfigError::UnmeasuredRicursiveBitrate)?;
    if bits != 5.0 || head != 8.0 {
        return Err(ConfigError::UnmeasuredRicursiveBitrate);
    }
    Ok(true)
}

/// ModelOpt NVFP4, groups of 16, no cache scheme, ignoring exactly the
/// embeddings, head and every layer's attention.
fn nvfp4_mlp(q: &Value, layers: usize) -> Result<bool, ConfigError> {
    let o = object(q)?;
    if !is_string(o.get("quant_method"), "modelopt")
        || !is_string(o.get("quant_algo"), "NVFP4")
    {
        return Err(ConfigError::UnsupportedRicursivePrecision);
    }
    for key in ["kv_cache_quant_algo", "kv_cache_scheme"] {
        if let Some(v) = o.get(key) {
            if !v.is_null() {
                return Err(ConfigError::UnsupportedRicursivePrecision);
            }
        }
    }
    let groups = object(
        o.get("config_groups")
            .ok_or(ConfigError::UnsupportedRicursivePrecision)?,
    )?;
    if groups.len() != 1 {
        return Err(ConfigError::UnsupportedRicursivePrecision);
    }
    let g = object(groups.values().next().unwrap())?;
    let w = object(
        g.get("weights")
            .ok_or(ConfigError::UnsupportedRicursivePrecision)?,
    )?;
    let num = |key: &str| -> Result<f64, ConfigError> {
        Ok(number(
            w.get(key)
                .ok_or(ConfigError::UnsupportedRicursivePrecision)?,
        )
        .unwrap_or(0.0))
    };
    if !is_string(w.get("type"), "float")
        || num("num_bits")? != 4.0
        || num("group_size")? != 16.0
    {
        return Err(ConfigError::UnsupportedRicursivePrecision);
    }
    let Some(Value::Array(ignore)) = o.get("ignore") else {
        return Err(ConfigError::UnsupportedRicursivePrecision);
    };
    let mut attention = [false; MAX_LAYERS];
    for item in ignore {
        let Some(name) = item.as_str() else {
            return Err(ConfigError::UnsupportedRicursivePrecision);
        };
        if name == "lm_head" || name == "model.embed_tokens" {
            continue;
        }
        let prefix = "model.layers.";
        let suffix = ".self_attn*";
        if !name.starts_with(prefix)
            || !name.ends_with(suffix)
            || name.len() <= prefix.len() + suffix.len()
        {
            return Err(ConfigError::UnsupportedRicursivePrecision);
        }
        let l: usize = name[prefix.len()..name.len() - suffix.len()]
            .parse()
            .map_err(|_| ConfigError::UnsupportedRicursivePrecision)?;
        if l >= layers || l >= MAX_LAYERS {
            return Err(ConfigError::UnsupportedRicursivePrecision);
        }
        attention[l] = true;
    }
    // every layer's attention stays bf16, as the kernels read it
    for &kept in &attention[..layers.min(MAX_LAYERS)] {
        if !kept {
            return Err(ConfigError::UnsupportedRicursivePrecision);
        }
    }
    Ok(true)
}

/// Upstream: `config.zig:261  pub fn parse`.
///
/// # Errors
/// [`ConfigError`] naming the refusal.
pub fn parse(bytes: &str) -> Result<Config, ConfigError> {
    let parsed: Value =
        serde_json::from_str(bytes).map_err(|_| ConfigError::BadRicursiveConfig)?;
    let root = object(&parsed)?;
    if !is_string(root.get("model_type"), "ricursive") {
        return Err(ConfigError::BadRicursiveConfig);
    }
    // the release's layer: gated attention (an fp32 gate), value residuals,
    // sliding and global layers, an untied head
    for key in [
        "use_gated_attention",
        "gate_full_precision",
        "use_valres",
        "is_hybrid_swa",
    ] {
        if !is_bool(root, key, true) {
            return Err(ConfigError::UnsupportedRicursiveGeometry);
        }
    }
    if !is_bool(root, "tie_word_embeddings", false) {
        return Err(ConfigError::UnsupportedRicursiveGeometry);
    }
    if !is_string(root.get("hidden_act"), "silu") {
        return Err(ConfigError::UnsupportedRicursiveGeometry);
    }
    for key in ["torch_dtype", "dtype"] {
        if let Some(d) = root.get(key) {
            if !is_string(Some(d), "bfloat16") {
                return Err(ConfigError::UnsupportedRicursivePrecision);
            }
        }
    }
    if root.contains_key("quantization") {
        return Err(ConfigError::UnsupportedRicursivePrecision);
    }
    if let Some(r) = root.get("rope_scaling") {
        if !r.is_null() {
            return Err(ConfigError::UnsupportedRicursiveRotary);
        }
    }
    let mut c = Config {
        hidden: size(root, "hidden_size")?,
        intermediate: size(root, "intermediate_size")?,
        layers: size(root, "num_hidden_layers")?,
        heads: size(root, "num_attention_heads")?,
        kv_heads: size(root, "num_key_value_heads")?,
        vocab: size(root, "vocab_size")?,
        eps: number(
            root.get("rms_norm_eps")
                .ok_or(ConfigError::BadRicursiveConfig)?,
        )? as f32,
        theta: number(root.get("rope_theta").ok_or(ConfigError::BadRicursiveConfig)?)?,
        window: size(root, "sliding_window")?,
        embed_scale: number(
            root.get("embed_scale")
                .ok_or(ConfigError::BadRicursiveConfig)?,
        )? as f32,
        clamp: number(
            root.get("ffn_clamp_threshold")
                .ok_or(ConfigError::BadRicursiveConfig)?,
        )? as f32,
        context: 0,
        fp4_mlp: false,
        exl3: false,
        global: [false; MAX_LAYERS],
        eos: [0; MAX_EOS],
        eos_count: 0,
    };
    if let Some(q) = root.get("quantization_config") {
        if exl3_pack(q)? {
            c.exl3 = true;
        } else {
            c.fp4_mlp = nvfp4_mlp(q, c.layers)?;
        }
    }
    if size(root, "head_dim")? != HEAD_DIM {
        return Err(ConfigError::UnsupportedRicursiveGeometry);
    }
    if c.layers > MAX_LAYERS || c.heads % c.kv_heads != 0 || c.group() > MAX_GROUP {
        return Err(ConfigError::UnsupportedRicursiveGeometry);
    }
    // the tensor-unit GEMM steps k by 256s; the row kernels read eight values a
    // lane over 256
    if c.hidden % 256 != 0 || c.intermediate % 256 != 0 || c.query_width() % 256 != 0 {
        return Err(ConfigError::UnsupportedRicursiveGeometry);
    }
    if c.eps.is_nan() || c.eps <= 0.0 || c.theta.is_nan() || c.theta <= 0.0 || c.embed_scale.is_nan() || c.embed_scale <= 0.0 || c.clamp.is_nan() || c.clamp <= 0.0 {
        return Err(ConfigError::BadRicursiveConfig);
    }
    layer_kinds(root, &mut c)?;
    c.context = size(root, "max_position_embeddings")?.min(MAX_CONTEXT);
    let eos = root.get("eos_token_id").ok_or(ConfigError::BadRicursiveEos)?;
    match eos {
        Value::Number(_) | Value::Array(_) => eos_ids(eos, &mut c)?,
        _ => return Err(ConfigError::BadRicursiveEos),
    }
    if c.eos_count == 0 {
        return Err(ConfigError::BadRicursiveEos);
    }
    Ok(c)
}

pub const FIXTURE: &str = include_str!("../fixtures/config.json");

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `config.zig:303  test "Ripple-65B-Preview's config is admitted with its geometry, layer kinds and end tokens"`.
    #[test]
    fn ripple_65b_previews_config_is_admitted_with_its_geometry_layer_kinds_and_end_tokens() {
        let c = parse(FIXTURE).unwrap();
        assert_eq!(c.qualification().unwrap().name, "Ripple-65B-Preview");
        assert_eq!(c.hidden, 5120);
        assert_eq!(c.intermediate, 40960);
        assert_eq!(c.layers, 80);
        assert_eq!(c.query_width(), 10240);
        assert_eq!(c.qkv_width(), 12288);
        assert_eq!(c.group(), 10);
        assert_eq!(c.window, 1024);
        assert_eq!(c.globals(), 16);
        for (i, &g) in c.global[..c.layers].iter().enumerate() {
            assert_eq!(g, i % 5 == 4);
        }
        assert_eq!(c.clamp, 20.0);
        assert_eq!(c.embed_scale, 71.55417527999327f64 as f32);
        assert_eq!(c.context, MAX_CONTEXT);
        assert_eq!(&c.eos[..c.eos_count], &[100265, 100257]);
    }

    /// Upstream: `config.zig:321  test "ricursive config: another geometry or layer is refused"`.
    #[test]
    fn ricursive_config_another_geometry_or_layer_is_refused() {
        let refused = [
            (
                "\"use_valres\": true",
                "\"use_valres\": false",
                ConfigError::UnsupportedRicursiveGeometry,
            ),
            (
                "\"gate_full_precision\": true",
                "\"gate_full_precision\": false",
                ConfigError::UnsupportedRicursiveGeometry,
            ),
            (
                "\"tie_word_embeddings\": false",
                "\"tie_word_embeddings\": true",
                ConfigError::UnsupportedRicursiveGeometry,
            ),
            (
                "\"head_dim\": 128",
                "\"head_dim\": 64",
                ConfigError::UnsupportedRicursiveGeometry,
            ),
            (
                "\"hidden_act\": \"silu\"",
                "\"hidden_act\": \"gelu\"",
                ConfigError::UnsupportedRicursiveGeometry,
            ),
            (
                "\"model_type\": \"ricursive\"",
                "\"model_type\": \"llama\"",
                ConfigError::BadRicursiveConfig,
            ),
            (
                "\"rope_theta\": 10000.0",
                "\"rope_theta\": 10000.0, \"rope_scaling\": {\"rope_type\": \"yarn\"}",
                ConfigError::UnsupportedRicursiveRotary,
            ),
            (
                "\"layer_types\": [\n    \"sliding_attention\"",
                "\"layer_types\": [\n    \"full_attention\"",
                ConfigError::UnsupportedRicursiveGeometry,
            ),
        ];
        for (from, to, err) in refused {
            assert!(FIXTURE.contains(from), "fixture lacks {from}");
            let bytes = FIXTURE.replace(from, to);
            assert_ne!(bytes, FIXTURE);
            assert_eq!(parse(&bytes), Err(err));
        }
        let other = FIXTURE.replace("\"sliding_window\": 1024", "\"sliding_window\": 4096");
        assert_eq!(
            parse(&other).unwrap().qualification(),
            Err(ConfigError::UnqualifiedRicursiveCheckpoint)
        );
    }

    fn with_nvfp4(extra: &str, skip: Option<usize>) -> String {
        let mut ignore = String::from("\"lm_head\", \"model.embed_tokens\"");
        for l in 0..80 {
            if Some(l) != skip {
                ignore.push_str(&format!(", \"model.layers.{l}.self_attn*\""));
            }
        }
        let q = format!(
            "\"model_type\": \"ricursive\", \"quantization_config\": {{{extra}\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\", \"config_groups\": {{\"group_0\": {{\"weights\": {{\"type\": \"float\", \"num_bits\": 4, \"group_size\": 16}}}}}}, \"ignore\": [{ignore}]}}"
        );
        FIXTURE.replace("\"model_type\": \"ricursive\"", &q)
    }

    /// Upstream: `config.zig:355  test "ricursive config: the NVFP4 release's scheme is admitted, a cache scheme or a quantized attention refused"`.
    #[test]
    fn ricursive_config_the_nvfp4_releases_scheme_is_admitted_a_cache_scheme_or_a_quantized_attention_refused()
    {
        let ok = with_nvfp4("", None);
        assert!(parse(&ok).unwrap().fp4_mlp);
        let cache = with_nvfp4("\"kv_cache_quant_algo\": \"FP8\", ", None);
        assert_eq!(parse(&cache), Err(ConfigError::UnsupportedRicursivePrecision));
        let attention = with_nvfp4("", Some(41));
        assert_eq!(
            parse(&attention),
            Err(ConfigError::UnsupportedRicursivePrecision)
        );
    }

    /// Upstream: `config.zig:368  test "ricursive config: an EXL3 pack is admitted as exl3, not as NVFP4"`.
    #[test]
    fn ricursive_config_an_exl3_pack_is_admitted_as_exl3_not_as_nvfp4() {
        let q = "\"model_type\": \"ricursive\", \"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 5.0, \"head_bits\": 8}";
        let bytes = FIXTURE.replace("\"model_type\": \"ricursive\"", q);
        let c = parse(&bytes).unwrap();
        assert!(c.exl3 && !c.fp4_mlp);
        assert_eq!(c.qualification().unwrap().name, "Ripple-65B-Preview");
        assert_eq!(c.metal(), Err(ConfigError::UnsupportedRicursivePrecision));
        parse(FIXTURE).unwrap().metal().unwrap();
    }

    /// Upstream: `config.zig:380  test "ricursive config: an EXL3 pack other than the measured 5.0-bit one is refused by name"`.
    #[test]
    fn ricursive_config_an_exl3_pack_other_than_the_measured_50_bit_one_is_refused_by_name() {
        for q in [
            "6.0, \"head_bits\": 8",
            "4.0, \"head_bits\": 8",
            "5.5, \"head_bits\": 8",
            "5.0, \"head_bits\": 6",
            "5.0",
        ] {
            let what = format!(
                "\"model_type\": \"ricursive\", \"quantization_config\": {{\"quant_method\": \"exl3\", \"bits\": {q}}}"
            );
            let bytes = FIXTURE.replace("\"model_type\": \"ricursive\"", &what);
            assert_eq!(parse(&bytes), Err(ConfigError::UnmeasuredRicursiveBitrate));
        }
    }

    /// Upstream: `config.zig:391  test "ricursive config: another layer pattern with the release's geometry is not qualified"`.
    #[test]
    fn ricursive_config_another_layer_pattern_with_the_releases_geometry_is_not_qualified() {
        let types = FIXTURE.replace(
            "\"layer_types\": [\n    \"sliding_attention\"",
            "\"layer_types\": [\n    \"full_attention\"",
        );
        let both = types.replace(
            "\"hybrid_layer_pattern\": [\n    1,",
            "\"hybrid_layer_pattern\": [\n    0,",
        );
        assert_eq!(
            parse(&both).unwrap().qualification(),
            Err(ConfigError::UnqualifiedRicursiveCheckpoint)
        );
    }
}
