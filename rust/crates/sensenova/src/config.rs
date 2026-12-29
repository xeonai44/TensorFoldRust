//! SenseNova-Loop config parsing, validation, step execution plan and
//! skipped-tensor policy.
//!
//! Port of `zig/src/families/sensenova_loop/config.zig` (563 lines).

use std::path::Path;

use serde_json::{Map, Value};
use tensorfold_core::qwen35_layers;

/// Upstream `config.zig:4  pub const max_layers`.
pub const MAX_LAYERS: usize = 128;
/// Upstream `config.zig:5  pub const max_steps`.
pub const MAX_STEPS: usize = 128;
/// Upstream `config.zig:6  pub const max_eos`.
pub const MAX_EOS: usize = 8;

/// Upstream `config.zig:8  pub const MhcRole`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhcRole {
    None,
    Enter,
    Inner,
    Exit,
    Both,
}

/// Upstream `config.zig:9  pub const LoopSettings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopSettings {
    pub start: u8,
    pub end: u8,
    pub eval_count: u32,
}

/// Upstream `config.zig:10  pub const MhcConfig`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhcConfig {
    pub start: u8,
    pub end: u8,
    pub streams: u8,
    pub iterations: u32,
    pub fixed_identity: bool,
    pub pre_scale: f64,
}

/// Upstream `config.zig:11  pub const ExecutionStep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionStep {
    pub exec: u8,
    pub phys: u8,
    pub state: u8,
    pub is_linear: bool,
    pub mhc_role: MhcRole,
}

/// Upstream `config.zig:13  pub const RopeConfig`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeConfig {
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rotary_dim: u32,
    pub yarn_factor: f64,
    pub original_max_position_embeddings: u32,
    pub ceiling: u32,
    pub mrope_interleaved: bool,
    pub mrope_section: [u32; 3],
}

/// Upstream `config.zig:24  pub const ExecutionPlan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub steps: Vec<ExecutionStep>,
    pub linear_states: u8,
    pub full_states: u8,
    pub loops: u32,
}

/// Upstream `config.zig:35  pub const Error`, including the
/// `qwen35_layers` refusals it unions and a labelled `Json`/`Io` mapping for
/// the parser and file reads (the Zig error set carries their native names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    UnsupportedModel,
    MissingField,
    BadLoopSettings,
    BadMhcConfig,
    MhcCrossesLoopBoundary,
    BadLayerTypes,
    MissingFullAttention,
    BadRopeConfig,
    MaxPositionExceedsCeiling,
    BadTiedHead,
    BadEos,
    MissingEos,
    TooManyEos,
    InvalidLoopCount,
    TooManyExecutionSteps,
    UnsupportedLayerTypes,
    BadFullAttentionInterval,
    LayerTypesContradictFullAttentionInterval,
    Json,
    Io,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidConfig => "InvalidConfig",
            Error::UnsupportedModel => "UnsupportedModel",
            Error::MissingField => "MissingField",
            Error::BadLoopSettings => "BadLoopSettings",
            Error::BadMhcConfig => "BadMhcConfig",
            Error::MhcCrossesLoopBoundary => "MhcCrossesLoopBoundary",
            Error::BadLayerTypes => "BadLayerTypes",
            Error::MissingFullAttention => "MissingFullAttention",
            Error::BadRopeConfig => "BadRopeConfig",
            Error::MaxPositionExceedsCeiling => "MaxPositionExceedsCeiling",
            Error::BadTiedHead => "BadTiedHead",
            Error::BadEos => "BadEos",
            Error::MissingEos => "MissingEos",
            Error::TooManyEos => "TooManyEos",
            Error::InvalidLoopCount => "InvalidLoopCount",
            Error::TooManyExecutionSteps => "TooManyExecutionSteps",
            Error::UnsupportedLayerTypes => "UnsupportedLayerTypes",
            Error::BadFullAttentionInterval => "BadFullAttentionInterval",
            Error::LayerTypesContradictFullAttentionInterval => {
                "LayerTypesContradictFullAttentionInterval"
            }
            Error::Json => "Json",
            Error::Io => "Io",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<qwen35_layers::Error> for Error {
    fn from(e: qwen35_layers::Error) -> Error {
        match e {
            qwen35_layers::Error::BadLayerTypes => Error::BadLayerTypes,
            qwen35_layers::Error::UnsupportedLayerTypes => Error::UnsupportedLayerTypes,
            qwen35_layers::Error::BadFullAttentionInterval => Error::BadFullAttentionInterval,
            qwen35_layers::Error::LayerTypesContradictFullAttentionInterval => {
                Error::LayerTypesContradictFullAttentionInterval
            }
        }
    }
}

/// Upstream `config.zig:54  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u8,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    pub linear_conv_kernel_dim: u32,
    pub vocab_size: u32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: u32,
    pub tie_word_embeddings: bool,
    pub mtp_num_hidden_layers: u32,
    pub loop_settings: LoopSettings,
    pub mhc: Option<MhcConfig>,
    pub rope: RopeConfig,
    pub is_linear: [bool; MAX_LAYERS],
    pub eos_buf: [u32; MAX_EOS],
    pub eos_len: u8,
}

impl Config {
    /// Upstream `config.zig:84  pub fn eos`.
    #[must_use]
    pub fn eos(&self) -> &[u32] {
        &self.eos_buf[..usize::from(self.eos_len)]
    }

    /// Upstream `config.zig:88  pub fn isLinear`.
    #[must_use]
    pub fn is_linear(&self, phys: usize) -> bool {
        self.is_linear[phys]
    }

    /// Upstream `config.zig:92  pub fn mhcRole`.
    #[must_use]
    pub fn mhc_role(&self, phys: u8) -> MhcRole {
        let Some(m) = self.mhc else {
            return MhcRole::None;
        };
        if phys < m.start || phys >= m.end {
            return MhcRole::None;
        }
        if m.end - m.start == 1 {
            return MhcRole::Both;
        }
        if phys == m.start {
            return MhcRole::Enter;
        }
        if phys == m.end - 1 {
            return MhcRole::Exit;
        }
        MhcRole::Inner
    }

    /// Upstream `config.zig:106  pub fn fillPlan`.
    ///
    /// Labelled adaptation: Rust returns the owned steps `Vec` rather than
    /// filling a caller `*[max_steps]ExecutionStep`.
    pub fn fill_plan(&self, loops_override: Option<u32>) -> Result<Vec<ExecutionStep>, Error> {
        let loops = loops_override.unwrap_or(self.loop_settings.eval_count);
        if loops == 0 {
            return Err(Error::InvalidLoopCount);
        }
        let body_len = usize::from(self.loop_settings.end - self.loop_settings.start);
        let loop_steps = body_len
            .checked_mul(usize::try_from(loops).map_err(|_| Error::TooManyExecutionSteps)?)
            .ok_or(Error::TooManyExecutionSteps)?;
        let total = usize::from(self.loop_settings.start)
            + loop_steps
            + usize::from(self.num_hidden_layers - self.loop_settings.end);
        if total > MAX_STEPS {
            return Err(Error::TooManyExecutionSteps);
        }

        let mut steps = Vec::with_capacity(total);
        let mut lin: u8 = 0;
        let mut full: u8 = 0;
        for p in 0..usize::from(self.loop_settings.start) {
            append_step(self, &mut steps, &mut lin, &mut full, p as u8);
        }
        for _ in 0..loops {
            for p in usize::from(self.loop_settings.start)..usize::from(self.loop_settings.end) {
                append_step(self, &mut steps, &mut lin, &mut full, p as u8);
            }
        }
        for p in usize::from(self.loop_settings.end)..usize::from(self.num_hidden_layers) {
            append_step(self, &mut steps, &mut lin, &mut full, p as u8);
        }
        Ok(steps)
    }

    /// Upstream `config.zig:128  pub fn executionPlan`.
    pub fn execution_plan(&self, loops_override: Option<u32>) -> Result<ExecutionPlan, Error> {
        let steps = self.fill_plan(loops_override)?;
        let mut lin: u8 = 0;
        let mut full: u8 = 0;
        for s in &steps {
            if s.is_linear {
                lin += 1;
            } else {
                full += 1;
            }
        }
        Ok(ExecutionPlan {
            steps,
            linear_states: lin,
            full_states: full,
            loops: loops_override.unwrap_or(self.loop_settings.eval_count),
        })
    }

    /// Upstream `config.zig:140  pub fn parse`.
    pub fn parse(config_bytes: &[u8]) -> Result<Config, Error> {
        Self::parse_with_generation(config_bytes, None)
    }

    /// Upstream `config.zig:144  pub fn parseWithGeneration`.
    pub fn parse_with_generation(
        config_bytes: &[u8],
        gen_bytes: Option<&[u8]>,
    ) -> Result<Config, Error> {
        let doc: Value = serde_json::from_slice(config_bytes).map_err(|_| Error::Json)?;
        let Value::Object(root) = doc else {
            return Err(Error::InvalidConfig);
        };
        let mt = root.get("model_type").ok_or(Error::UnsupportedModel)?;
        if mt.as_str() != Some("sensenova_loop") {
            return Err(Error::UnsupportedModel);
        }

        let tower = text_tower(&root)?;
        if let Some(tmt) = tower.get("model_type") {
            let Some(s) = tmt.as_str() else {
                return Err(Error::UnsupportedModel);
            };
            if !(s == "qwen3_5_text" || s == "sensenova_loop_text" || s == "sensenova_loop") {
                return Err(Error::UnsupportedModel);
            }
        }

        let gen_obj: Option<Map<String, Value>> = match gen_bytes {
            Some(gb) => {
                let gdoc: Value = serde_json::from_slice(gb).map_err(|_| Error::Json)?;
                match gdoc {
                    Value::Object(o) => Some(o),
                    _ => return Err(Error::InvalidConfig),
                }
            }
            None => None,
        };
        parse_objects(&root, &tower, gen_obj.as_ref())
    }

    /// Upstream `config.zig:176  pub fn read`.
    pub fn read(dir: &Path) -> Result<Config, Error> {
        let cfg_bytes = std::fs::read(dir.join("config.json")).map_err(|_| Error::Io)?;
        if cfg_bytes.len() > 1 << 22 {
            return Err(Error::Io);
        }
        let gen_path = dir.join("generation_config.json");
        let gen_bytes = match std::fs::read(&gen_path) {
            Ok(b) => {
                if b.len() > 1 << 20 {
                    return Err(Error::Io);
                }
                Some(b)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => return Err(Error::Io),
        };
        Self::parse_with_generation(&cfg_bytes, gen_bytes.as_deref())
    }
}

/// Checkpoint tensors omitted by TensorFold's loader (unused gating logits).
/// Upstream `config.zig:177  pub fn isSkippedTensor`.
#[must_use]
pub fn is_skipped_tensor(name: &str) -> bool {
    name == "model.language_model.loop_gate.logits"
        || name == "language_model.loop_gate.logits"
        || name == "loop_gate.logits"
}

fn append_step(
    cfg: &Config,
    steps: &mut Vec<ExecutionStep>,
    lin: &mut u8,
    full: &mut u8,
    phys: u8,
) {
    let is_lin = cfg.is_linear[usize::from(phys)];
    let state = if is_lin {
        let s = *lin;
        *lin += 1;
        s
    } else {
        let s = *full;
        *full += 1;
        s
    };
    steps.push(ExecutionStep {
        exec: steps.len() as u8,
        phys,
        state,
        is_linear: is_lin,
        mhc_role: cfg.mhc_role(phys),
    });
}

fn text_tower(root: &Map<String, Value>) -> Result<Map<String, Value>, Error> {
    match root.get("text_config") {
        None => Ok(root.clone()),
        Some(Value::Null) => Ok(root.clone()),
        Some(Value::Object(o)) => Ok(o.clone()),
        Some(_) => Err(Error::InvalidConfig),
    }
}

fn parse_objects(
    root: &Map<String, Value>,
    tower: &Map<String, Value>,
    generation: Option<&Map<String, Value>>,
) -> Result<Config, Error> {
    let hidden = req_pos_u32(tower, root, "hidden_size")?;
    let intermediate = req_pos_u32(tower, root, "intermediate_size")?;
    let n_layers_u = req_pos_u32(tower, root, "num_hidden_layers")?;
    if n_layers_u as usize > MAX_LAYERS {
        return Err(Error::InvalidConfig);
    }
    let n_layers = n_layers_u as u8;
    let heads = req_pos_u32(tower, root, "num_attention_heads")?;
    let kv_heads = req_pos_u32(tower, root, "num_key_value_heads")?;
    if heads % kv_heads != 0 {
        return Err(Error::InvalidConfig);
    }
    let head_dim = match opt_field(tower, root, "head_dim") {
        Some(v) => pos_u32_val(v)?,
        None => hidden / heads,
    };
    if head_dim == 0 {
        return Err(Error::InvalidConfig);
    }
    let lin_k_heads = req_pos_u32(tower, root, "linear_num_key_heads")?;
    let lin_v_heads = req_pos_u32(tower, root, "linear_num_value_heads")?;
    if lin_v_heads % lin_k_heads != 0 {
        return Err(Error::InvalidConfig);
    }
    let eps_f64 = match opt_field(tower, root, "rms_norm_eps") {
        Some(v) => finite_num(v)?,
        None => 1e-6,
    };
    if eps_f64 <= 0.0 {
        return Err(Error::InvalidConfig);
    }
    let max_pos = req_pos_u32(tower, root, "max_position_embeddings")?;

    check_model_flags(tower)?;
    let mut is_linear = [false; MAX_LAYERS];
    parse_layer_types(tower, n_layers, &mut is_linear)?;
    let loop_settings = parse_loop(root, n_layers)?;
    let mhc = parse_mhc(root, n_layers, loop_settings)?;
    let rope = parse_rope(tower, root, head_dim, max_pos)?;

    let mut cfg = Config {
        hidden_size: hidden,
        intermediate_size: intermediate,
        num_hidden_layers: n_layers,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim,
        linear_num_key_heads: lin_k_heads,
        linear_num_value_heads: lin_v_heads,
        linear_key_head_dim: req_pos_u32(tower, root, "linear_key_head_dim")?,
        linear_value_head_dim: req_pos_u32(tower, root, "linear_value_head_dim")?,
        linear_conv_kernel_dim: req_pos_u32(tower, root, "linear_conv_kernel_dim")?,
        vocab_size: req_pos_u32(tower, root, "vocab_size")?,
        rms_norm_eps: eps_f64 as f32,
        max_position_embeddings: max_pos,
        tie_word_embeddings: parse_tied(root, tower)?,
        mtp_num_hidden_layers: match opt_field(tower, root, "mtp_num_hidden_layers") {
            Some(v) => non_neg_u32_val(v)?,
            None => 0,
        },
        loop_settings,
        mhc,
        rope,
        is_linear,
        eos_buf: [0; MAX_EOS],
        eos_len: 0,
    };
    collect_all_eos(&mut cfg, root, tower, generation)?;
    Ok(cfg)
}

fn check_model_flags(tower: &Map<String, Value>) -> Result<(), Error> {
    if let Some(v) = tower.get("hidden_act") {
        if v.as_str() != Some("silu") {
            return Err(Error::InvalidConfig);
        }
    }
    if let Some(v) = tower.get("attn_output_gate") {
        if v.as_bool() != Some(true) {
            return Err(Error::InvalidConfig);
        }
    }
    if let Some(v) = tower.get("attention_bias") {
        if v.as_bool() != Some(false) {
            return Err(Error::InvalidConfig);
        }
    }
    if let Some(v) = tower.get("mamba_ssm_dtype") {
        if v.as_str() != Some("float32") {
            return Err(Error::InvalidConfig);
        }
    }
    Ok(())
}

fn parse_tied(root: &Map<String, Value>, tower: &Map<String, Value>) -> Result<bool, Error> {
    let inner = opt_bool(tower.get("tie_word_embeddings"))?;
    let outer = opt_bool(root.get("tie_word_embeddings"))?;
    if let (Some(i), Some(o)) = (inner, outer) {
        if i != o {
            return Err(Error::BadTiedHead);
        }
    }
    Ok(inner.or(outer).unwrap_or(false))
}

fn opt_bool(v: Option<&Value>) -> Result<Option<bool>, Error> {
    match v {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(Error::BadTiedHead),
    }
}

fn parse_layer_types(
    tower: &Map<String, Value>,
    n_layers: u8,
    out: &mut [bool; MAX_LAYERS],
) -> Result<(), Error> {
    let mut full = [false; MAX_LAYERS];
    qwen35_layers::read(&mut full[..usize::from(n_layers)], tower)?;
    let mut has_full = false;
    for i in 0..usize::from(n_layers) {
        out[i] = !full[i];
        if full[i] {
            has_full = true;
        }
    }
    if !has_full {
        return Err(Error::MissingFullAttention);
    }
    Ok(())
}

fn parse_loop(root: &Map<String, Value>, n_layers: u8) -> Result<LoopSettings, Error> {
    let Some(Value::Object(o)) = root.get("loop_settings") else {
        return Err(Error::BadLoopSettings);
    };
    if let Some(ug) = o.get("use_gate") {
        if ug.as_bool() != Some(false) {
            return Err(Error::BadLoopSettings);
        }
    }
    let sv = o.get("start").ok_or(Error::BadLoopSettings)?;
    let ev = o.get("end").ok_or(Error::BadLoopSettings)?;
    let cv = o.get("eval_count").ok_or(Error::BadLoopSettings)?;
    let csv = o.get("counts").ok_or(Error::BadLoopSettings)?;
    let (Some(sv), Some(ev), Some(cv)) = (sv.as_i64(), ev.as_i64(), cv.as_i64()) else {
        return Err(Error::BadLoopSettings);
    };
    if sv < 0 || ev <= sv || ev > i64::from(n_layers) || cv < 1 {
        return Err(Error::BadLoopSettings);
    }
    let Value::Array(counts) = csv else {
        return Err(Error::BadLoopSettings);
    };
    if counts.len() != 1 {
        return Err(Error::BadLoopSettings);
    }
    if counts[0].as_i64() != Some(cv) {
        return Err(Error::BadLoopSettings);
    }
    let eval_count = u32::try_from(cv).map_err(|_| Error::BadLoopSettings)?;
    Ok(LoopSettings {
        start: sv as u8,
        end: ev as u8,
        eval_count,
    })
}

fn parse_mhc(
    root: &Map<String, Value>,
    n_layers: u8,
    loop_settings: LoopSettings,
) -> Result<Option<MhcConfig>, Error> {
    let mv = match root.get("mhc") {
        None => return Ok(None),
        Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    let Value::Object(o) = mv else {
        return Err(Error::BadMhcConfig);
    };
    for k in o.keys() {
        let known = matches!(
            k.as_str(),
            "start" | "end" | "streams" | "iterations" | "fixed_identity" | "pre_scale"
        );
        if !known {
            return Err(Error::BadMhcConfig);
        }
    }
    let sv = o.get("start").ok_or(Error::BadMhcConfig)?;
    let ev = o.get("end").ok_or(Error::BadMhcConfig)?;
    let stv = o.get("streams").ok_or(Error::BadMhcConfig)?;
    let itv = o.get("iterations").ok_or(Error::BadMhcConfig)?;
    let fiv = o.get("fixed_identity").ok_or(Error::BadMhcConfig)?;
    let (Some(sv), Some(ev), Some(stv), Some(itv)) =
        (sv.as_i64(), ev.as_i64(), stv.as_i64(), itv.as_i64())
    else {
        return Err(Error::BadMhcConfig);
    };
    let Some(fixed_identity) = fiv.as_bool() else {
        return Err(Error::BadMhcConfig);
    };
    if sv < 0 || ev <= sv || ev > i64::from(n_layers) {
        return Err(Error::BadMhcConfig);
    }
    if stv != 2 && stv != 4 {
        return Err(Error::BadMhcConfig);
    }
    if itv < 1 {
        return Err(Error::BadMhcConfig);
    }
    let pre_scale = match o.get("pre_scale") {
        Some(pv) => finite_num(pv).map_err(|_| Error::BadMhcConfig)?,
        None => 1.0,
    };
    if pre_scale <= 0.0 {
        return Err(Error::BadMhcConfig);
    }

    let ms = sv as u8;
    let me = ev as u8;
    let valid_phase = (me <= loop_settings.start)
        || (loop_settings.start <= ms && me <= loop_settings.end)
        || (loop_settings.end <= ms && me <= n_layers);
    if !valid_phase {
        return Err(Error::MhcCrossesLoopBoundary);
    }
    let iterations = u32::try_from(itv).map_err(|_| Error::BadMhcConfig)?;
    Ok(Some(MhcConfig {
        start: ms,
        end: me,
        streams: stv as u8,
        iterations,
        fixed_identity,
        pre_scale,
    }))
}

fn parse_rope(
    tower: &Map<String, Value>,
    root: &Map<String, Value>,
    head_dim: u32,
    max_pos: u32,
) -> Result<RopeConfig, Error> {
    let rv = opt_field(tower, root, "rope_parameters")
        .or_else(|| opt_field(tower, root, "rope_scaling"))
        .ok_or(Error::BadRopeConfig)?;
    let Value::Object(rope) = rv else {
        return Err(Error::BadRopeConfig);
    };
    let rt = rope
        .get("rope_type")
        .or_else(|| rope.get("type"))
        .ok_or(Error::BadRopeConfig)?;
    if rt.as_str() != Some("yarn") {
        return Err(Error::BadRopeConfig);
    }

    let factor = finite_num(rope.get("factor").ok_or(Error::BadRopeConfig)?)
        .map_err(|_| Error::BadRopeConfig)?;
    if factor < 1.0 {
        return Err(Error::BadRopeConfig);
    }
    let orig = pos_u32_val(
        rope.get("original_max_position_embeddings")
            .ok_or(Error::BadRopeConfig)?,
    )
    .map_err(|_| Error::BadRopeConfig)?;
    let ceil_f = f64::from(orig) * factor;
    if !ceil_f.is_finite() || ceil_f > f64::from(u32::MAX) {
        return Err(Error::BadRopeConfig);
    }
    let ceiling: u32 = ceil_f.round() as u32;
    if max_pos > ceiling {
        return Err(Error::MaxPositionExceedsCeiling);
    }

    let theta = finite_num(
        rope.get("rope_theta")
            .or_else(|| opt_field(tower, root, "rope_theta"))
            .ok_or(Error::BadRopeConfig)?,
    )
    .map_err(|_| Error::BadRopeConfig)?;
    if theta <= 0.0 {
        return Err(Error::BadRopeConfig);
    }
    let prf = finite_num(
        rope.get("partial_rotary_factor")
            .or_else(|| opt_field(tower, root, "partial_rotary_factor"))
            .ok_or(Error::BadRopeConfig)?,
    )
    .map_err(|_| Error::BadRopeConfig)?;
    if prf <= 0.0 || prf > 1.0 {
        return Err(Error::BadRopeConfig);
    }
    let rotary_dim: u32 = (f64::from(head_dim) * prf).round() as u32;
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(Error::BadRopeConfig);
    }

    let mi = rope.get("mrope_interleaved").ok_or(Error::BadRopeConfig)?;
    if mi.as_bool() != Some(true) {
        return Err(Error::BadRopeConfig);
    }
    let ms = rope.get("mrope_section").ok_or(Error::BadRopeConfig)?;
    let Value::Array(items) = ms else {
        return Err(Error::BadRopeConfig);
    };
    if items.len() != 3 {
        return Err(Error::BadRopeConfig);
    }
    let mut sec = [0u32; 3];
    let mut sum: u32 = 0;
    for (item, dst) in items.iter().zip(sec.iter_mut()) {
        *dst = non_neg_u32_val(item).map_err(|_| Error::BadRopeConfig)?;
        sum = sum.checked_add(*dst).ok_or(Error::BadRopeConfig)?;
    }
    if sum.checked_mul(2) != Some(rotary_dim) {
        return Err(Error::BadRopeConfig);
    }
    Ok(RopeConfig {
        rope_theta: theta,
        partial_rotary_factor: prf,
        rotary_dim,
        yarn_factor: factor,
        original_max_position_embeddings: orig,
        ceiling,
        mrope_interleaved: true,
        mrope_section: sec,
    })
}

fn collect_all_eos(
    cfg: &mut Config,
    root: &Map<String, Value>,
    tower: &Map<String, Value>,
    generation: Option<&Map<String, Value>>,
) -> Result<(), Error> {
    let holders = [
        tower.get("eos_token_id"),
        root.get("eos_token_id"),
        generation.and_then(|g| g.get("eos_token_id")),
    ];
    for v in holders.into_iter().flatten() {
        collect_eos(cfg, v)?;
    }
    if cfg.eos_len == 0 {
        return Err(Error::MissingEos);
    }
    Ok(())
}

fn collect_eos(cfg: &mut Config, v: &Value) -> Result<(), Error> {
    match v {
        Value::Null => Ok(()),
        Value::Array(arr) => {
            for item in arr {
                collect_eos(cfg, item)?;
            }
            Ok(())
        }
        Value::Number(n) => {
            let Some(i) = n.as_i64() else {
                return Err(Error::BadEos);
            };
            if i < 0 || i >= i64::from(cfg.vocab_size) {
                return Err(Error::BadEos);
            }
            let id = i as u32;
            if cfg.eos().contains(&id) {
                return Ok(());
            }
            if usize::from(cfg.eos_len) == MAX_EOS {
                return Err(Error::TooManyEos);
            }
            cfg.eos_buf[usize::from(cfg.eos_len)] = id;
            cfg.eos_len += 1;
            Ok(())
        }
        _ => Err(Error::BadEos),
    }
}

fn opt_field<'a>(
    a: &'a Map<String, Value>,
    b: &'a Map<String, Value>,
    key: &str,
) -> Option<&'a Value> {
    a.get(key).or_else(|| b.get(key))
}

fn req_pos_u32(
    a: &Map<String, Value>,
    b: &Map<String, Value>,
    key: &str,
) -> Result<u32, Error> {
    let v = opt_field(a, b, key).ok_or(Error::MissingField)?;
    pos_u32_val(v)
}

fn pos_u32_val(v: &Value) -> Result<u32, Error> {
    let Some(n) = v.as_number() else {
        return Err(Error::InvalidConfig);
    };
    // Zig `std.json.Value.integer`: whole JSON integers only, never floats.
    let val = if let Some(i) = n.as_i64() {
        i
    } else if let Some(u) = n.as_u64() {
        return if u == 0 || u > u64::from(u32::MAX) {
            Err(Error::InvalidConfig)
        } else {
            Ok(u as u32)
        };
    } else {
        return Err(Error::InvalidConfig);
    };
    if val <= 0 || val > i64::from(u32::MAX) {
        return Err(Error::InvalidConfig);
    }
    Ok(val as u32)
}

fn non_neg_u32_val(v: &Value) -> Result<u32, Error> {
    let Some(n) = v.as_number() else {
        return Err(Error::InvalidConfig);
    };
    let val = if let Some(i) = n.as_i64() {
        i
    } else if let Some(u) = n.as_u64() {
        return if u > u64::from(u32::MAX) {
            Err(Error::InvalidConfig)
        } else {
            Ok(u as u32)
        };
    } else {
        return Err(Error::InvalidConfig);
    };
    if val < 0 || val > i64::from(u32::MAX) {
        return Err(Error::InvalidConfig);
    }
    Ok(val as u32)
}

fn finite_num(v: &Value) -> Result<f64, Error> {
    let Some(n) = v.as_number() else {
        return Err(Error::InvalidConfig);
    };
    let f: f64 = if let Some(i) = n.as_i64() {
        i as f64
    } else if let Some(u) = n.as_u64() {
        u as f64
    } else if let Some(x) = n.as_f64() {
        x
    } else {
        return Err(Error::InvalidConfig);
    };
    if !f.is_finite() {
        return Err(Error::InvalidConfig);
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_LAYERS: &str = "[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",\
\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"]";

    fn sample_cfg() -> String {
        format!(
            "{{\"model_type\":\"sensenova_loop\",\"eos_token_id\":248046,\"tie_word_embeddings\":false,\
\"loop_settings\":{{\"start\":4,\"end\":28,\"eval_count\":2,\"counts\":[2]}},\
\"mhc\":{{\"start\":4,\"end\":28,\"streams\":2,\"iterations\":20,\"fixed_identity\":false,\"pre_scale\":1.0}},\
\"text_config\":{{\"model_type\":\"qwen3_5_text\",\"hidden_size\":4096,\"intermediate_size\":12288,\
\"num_hidden_layers\":32,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":256,\
\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,\"linear_key_head_dim\":128,\
\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\"vocab_size\":248320,\"rms_norm_eps\":1e-6,\
\"max_position_embeddings\":524288,\"eos_token_id\":248044,\"mtp_num_hidden_layers\":0,\
\"hidden_act\":\"silu\",\"attn_output_gate\":true,\"attention_bias\":false,\"mamba_ssm_dtype\":\"float32\",\
\"layer_types\":{SAMPLE_LAYERS},\
\"rope_parameters\":{{\"rope_type\":\"yarn\",\"factor\":2.0,\"original_max_position_embeddings\":262144,\
\"rope_theta\":10000000,\"partial_rotary_factor\":0.25,\"mrope_interleaved\":true,\"mrope_section\":[11,11,10]}}}}}}"
        )
    }

    #[test]
    fn sensenova_loop_config_parses_9b_release_config_yarn_ceiling_and_56_step_plan() {
        // upstream families/sensenova_loop/config.zig:474
        let cfg = Config::parse_with_generation(
            sample_cfg().as_bytes(),
            Some(b"{\"eos_token_id\":[248044,248046]}"),
        )
        .unwrap();
        assert_eq!(cfg.hidden_size, 4096);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.rope.ceiling, 524288);
        assert_eq!(cfg.rope.rotary_dim, 64);
        assert_eq!(cfg.eos(), &[248044, 248046]);
        assert_eq!(cfg.mtp_num_hidden_layers, 0);
        assert!(!cfg.tie_word_embeddings);

        let plan = cfg.execution_plan(None).unwrap();
        assert_eq!(plan.steps.len(), 56);
        assert_eq!(plan.linear_states, 42);
        assert_eq!(plan.full_states, 14);
        assert_eq!(plan.steps[3].mhc_role, MhcRole::None);
        assert_eq!(plan.steps[4].mhc_role, MhcRole::Enter);
        assert_eq!(plan.steps[4].phys, 4);
        assert_eq!(plan.steps[5].mhc_role, MhcRole::Inner);
        assert_eq!(plan.steps[27].mhc_role, MhcRole::Exit);
        assert_eq!(plan.steps[28].mhc_role, MhcRole::Enter);
        assert_eq!(plan.steps[28].phys, 4);
        assert_eq!(plan.steps[51].mhc_role, MhcRole::Exit);
        assert_eq!(plan.steps[51].phys, 27);
        assert_eq!(plan.steps[52].mhc_role, MhcRole::None);
        assert!(!plan.steps[55].is_linear);
        assert_eq!(plan.steps[55].state, 13);
    }

    #[test]
    fn sensenova_loop_config_loops_override_boundary_refusals_top_level_fallback_and_skipped_tensors() {
        // upstream families/sensenova_loop/config.zig:504
        let sample = sample_cfg();
        let cfg = Config::parse(sample.as_bytes()).unwrap();
        let p1 = cfg.execution_plan(Some(1)).unwrap();
        assert_eq!(p1.steps.len(), 32);
        let p4 = cfg.execution_plan(Some(4)).unwrap();
        assert_eq!(p4.steps.len(), 104);
        assert_eq!(cfg.execution_plan(Some(0)), Err(Error::InvalidLoopCount));
        assert_eq!(
            cfg.execution_plan(Some(6)),
            Err(Error::TooManyExecutionSteps)
        );

        let cross = sample.replace(
            "\"mhc\":{\"start\":4,\"end\":28",
            "\"mhc\":{\"start\":3,\"end\":28",
        );
        assert_eq!(
            Config::parse(cross.as_bytes()),
            Err(Error::MhcCrossesLoopBoundary)
        );

        let gate_on = sample.replace(
            "\"counts\":[2]",
            "\"counts\":[2],\"use_gate\":true",
        );
        assert_eq!(
            Config::parse(gate_on.as_bytes()),
            Err(Error::BadLoopSettings)
        );

        let bad_ceil = sample.replace("524288", "524289");
        assert_eq!(
            Config::parse(bad_ceil.as_bytes()),
            Err(Error::MaxPositionExceedsCeiling)
        );

        let flat = r#"{"model_type":"sensenova_loop","hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":8,
 "num_attention_heads":8,"num_key_value_heads":2,"head_dim":128,"linear_num_key_heads":8,
 "linear_num_value_heads":16,"linear_key_head_dim":64,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,
 "vocab_size":32000,"max_position_embeddings":8192,"eos_token_id":[1,2],"mtp_num_hidden_layers":1,
 "loop_settings":{"start":2,"end":6,"eval_count":2,"counts":[2],"use_gate":false},
 "mhc":{"start":2,"end":6,"streams":2,"iterations":20,"fixed_identity":false,"pre_scale":0.5},
 "rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":4096,
  "rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[5,5,6]}}"#;
        let fc = Config::parse(flat.as_bytes()).unwrap();
        assert_eq!(fc.mtp_num_hidden_layers, 1);
        assert_eq!(fc.mhc.unwrap().pre_scale, 0.5);
        assert!(is_skipped_tensor("model.language_model.loop_gate.logits"));
        assert!(is_skipped_tensor("loop_gate.logits"));
        assert!(!is_skipped_tensor(
            "model.language_model.layers.4.mhc_attn.weight"
        ));
    }

    #[test]
    fn sensenova_loop_config_one_layer_mhc_role_is_both_and_fixed_identity_4_stream_parse() {
        // upstream families/sensenova_loop/config.zig:546
        let sample = sample_cfg();
        let one = sample.replace(
            "\"mhc\":{\"start\":4,\"end\":28",
            "\"mhc\":{\"start\":4,\"end\":5",
        );
        let c1 = Config::parse(one.as_bytes()).unwrap();
        assert_eq!(c1.mhc_role(4), MhcRole::Both);
        let p1 = c1.execution_plan(None).unwrap();
        assert_eq!(p1.steps[4].mhc_role, MhcRole::Both);
        assert_eq!(p1.steps[5].mhc_role, MhcRole::None);
        assert_eq!(p1.steps[28].mhc_role, MhcRole::Both);

        let fi = sample.replace(
            "\"streams\":2,\"iterations\":20,\"fixed_identity\":false",
            "\"streams\":4,\"iterations\":1001,\"fixed_identity\":true",
        );
        let c2 = Config::parse(fi.as_bytes()).unwrap();
        assert!(c2.mhc.unwrap().fixed_identity);
        assert_eq!(c2.mhc.unwrap().streams, 4);
    }

    // port-added: model/tower admission, flags, tied-head conflicts, rope and
    // eos refusals, directory read with missing generation config, and the
    // qwen35_layers refusals mapped by name.
    #[test]
    fn sensenova_loop_config_refuses_bad_models_flags_rope_eos_and_reads_a_directory() {
        let sample = sample_cfg();
        assert_eq!(
            Config::parse(br#"[]"#),
            Err(Error::InvalidConfig)
        );
        assert_eq!(
            Config::parse(br#"{"model_type":"other"}"#),
            Err(Error::UnsupportedModel)
        );
        assert_eq!(
            Config::parse(br#"{"model_type":"sensenova_loop"}"#),
            Err(Error::MissingField)
        );
        let wrong_tower = sample.replace("\"qwen3_5_text\"", "\"qwen3\"");
        assert_eq!(
            Config::parse(wrong_tower.as_bytes()),
            Err(Error::UnsupportedModel)
        );
        let bad_act = sample.replace("\"hidden_act\":\"silu\"", "\"hidden_act\":\"gelu\"");
        assert_eq!(
            Config::parse(bad_act.as_bytes()),
            Err(Error::InvalidConfig)
        );
        let bad_bias = sample.replace("\"attention_bias\":false", "\"attention_bias\":true");
        assert_eq!(
            Config::parse(bad_bias.as_bytes()),
            Err(Error::InvalidConfig)
        );
        let bad_tied = sample.replace(
            "\"text_config\":{",
            "\"text_config\":{\"tie_word_embeddings\":true,",
        );
        assert_eq!(Config::parse(bad_tied.as_bytes()), Err(Error::BadTiedHead));
        let bad_layers = sample.replacen(
            "\"linear_attention\"",
            "\"sliding_attention\"",
            1,
        );
        assert_eq!(
            Config::parse(bad_layers.as_bytes()),
            Err(Error::UnsupportedLayerTypes)
        );
        let no_full = sample.replace("full_attention", "linear_attention");
        assert_eq!(
            Config::parse(no_full.as_bytes()),
            Err(Error::MissingFullAttention)
        );
        let bad_mhc = sample.replace("\"streams\":2", "\"streams\":3");
        assert_eq!(
            Config::parse(bad_mhc.as_bytes()),
            Err(Error::BadMhcConfig)
        );
        let unknown_mhc = sample.replace(
            "\"mhc\":{",
            "\"mhc\":{\"other\":1,",
        );
        assert_eq!(
            Config::parse(unknown_mhc.as_bytes()),
            Err(Error::BadMhcConfig)
        );
        let bad_rope = sample.replace("\"rope_type\":\"yarn\"", "\"rope_type\":\"default\"");
        assert_eq!(
            Config::parse(bad_rope.as_bytes()),
            Err(Error::BadRopeConfig)
        );
        let bad_section = sample.replace("\"mrope_section\":[11,11,10]", "\"mrope_section\":[11,11,11]");
        assert_eq!(
            Config::parse(bad_section.as_bytes()),
            Err(Error::BadRopeConfig)
        );
        let bad_eos = sample.replace("\"eos_token_id\":248046", "\"eos_token_id\":-1");
        assert_eq!(Config::parse(bad_eos.as_bytes()), Err(Error::BadEos));
        let no_eos = sample
            .replace("\"eos_token_id\":248046,", "")
            .replace("\"eos_token_id\":248044,", "");
        assert_eq!(Config::parse(no_eos.as_bytes()), Err(Error::MissingEos));
        let too_many = sample.replace(
            "\"eos_token_id\":248046",
            "\"eos_token_id\":[1,2,3,4,5,6,7,8,9]",
        );
        assert_eq!(Config::parse(too_many.as_bytes()), Err(Error::TooManyEos));
        assert_eq!(Config::parse(b"{"), Err(Error::Json));

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-sensenova-config-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), sample.as_bytes()).unwrap();
        let read = Config::read(&dir).unwrap();
        assert_eq!(read.hidden_size, 4096);
        std::fs::write(
            dir.join("generation_config.json"),
            b"{\"eos_token_id\":[248044,248046]}",
        )
        .unwrap();
        let read = Config::read(&dir).unwrap();
        assert_eq!(read.eos(), &[248044, 248046]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
