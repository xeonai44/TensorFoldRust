//! Ling-3.1-flash's shape from `config.json` (`bailing_hybrid`), the schedule
//! and quantization helpers the CPU forward reads.
//!
//! Port of the host shape/config half of `zig/src/families/ling/config.zig`
//! (557 lines). The JSON parser's refusals and the full `parse` builder remain
//! a later slice; the CPU forward tests construct `Config` directly.

use crate::route;

/// Backbone plus MTP layers the per-layer tables hold (Ling-3.1-flash: 72 + 1).
pub const MAX_LAYERS: usize = 80;
/// The fixed KDA/MLA widths (`config.zig  fixed`).
pub const FIXED_KDA_DIM: u32 = 128;
pub const FIXED_CONV: u32 = 4;
pub const FIXED_KV_LORA: u32 = 512;
pub const FIXED_NOPE: u32 = 128;
pub const FIXED_V_DIM: u32 = 128;
pub const FIXED_ROPE: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Kda,
    Mla,
}

/// Group-limited routing as the CUDA and Metal kernels take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Groups {
    pub n: u32,
    pub keep: u32,
}

/// Layer `i`'s SwiGLU clamps, 0 for none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Limits {
    pub routed: f32,
    pub shared: f32,
    pub dense: f32,
}

/// MLA's rope pairs: `true` is GPT-J (adjacent pairs), `false` NeoX (halves).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RopeStyle {
    #[default]
    Gptj,
    Neox,
}

/// A linear's format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quant {
    #[default]
    Bf16,
    Fp8Block128,
    Nvfp4,
}

/// The admitted config shape (`config.zig  Config`).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub eps: f32,
    pub rope_theta: f64,
    pub rope_dim: u32,
    pub rope_style: RopeStyle,
    pub group: u32,
    pub dense_layers: u32,
    pub dense_inter: u32,
    pub kda_heads: u32,
    pub kda_dim: u32,
    pub conv: u32,
    pub lower_bound: f32,
    pub mla_heads: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    pub nope: u32,
    pub v_dim: u32,
    pub head_gate: bool,
    pub experts: u32,
    pub topk: u32,
    pub n_group: u32,
    pub topk_group: u32,
    pub routed_scale: f32,
    pub norm_topk: bool,
    pub expert_bias: bool,
    pub moe_inter: u32,
    pub shared_inter: u32,
    pub expert_limit: [f32; MAX_LAYERS],
    pub shared_limit: [f32; MAX_LAYERS],
    pub mtp: u32,
    pub tie: bool,
    pub eos: [u32; 4],
    pub eos_n: u32,
    pub bos: Option<u32>,
    pub quant: Quant,
    pub plain_text: [u8; 8192],
    pub plain_ends: [u16; 512],
    pub plain_n: u32,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            hidden: 0,
            layers: 0,
            vocab: 0,
            eps: 0.0,
            rope_theta: 0.0,
            rope_dim: 0,
            rope_style: RopeStyle::Gptj,
            group: 0,
            dense_layers: 0,
            dense_inter: 0,
            kda_heads: 0,
            kda_dim: 0,
            conv: 0,
            lower_bound: 0.0,
            mla_heads: 0,
            q_lora: 0,
            kv_lora: 0,
            nope: 0,
            v_dim: 0,
            head_gate: false,
            experts: 0,
            topk: 0,
            n_group: 0,
            topk_group: 0,
            routed_scale: 0.0,
            norm_topk: false,
            expert_bias: false,
            moe_inter: 0,
            shared_inter: 0,
            expert_limit: [0.0; MAX_LAYERS],
            shared_limit: [0.0; MAX_LAYERS],
            mtp: 0,
            tie: false,
            eos: [0; 4],
            eos_n: 0,
            bos: None,
            quant: Quant::Bf16,
            plain_text: [0; 8192],
            plain_ends: [0; 512],
            plain_n: 0,
        }
    }
}

impl Config {
    /// Layer `i`'s mixer: MLA on each group's last layer and the tail past
    /// the last full group.
    ///
    /// Upstream: `config.zig:83  pub fn kind`.
    #[must_use]
    pub fn kind(&self, i: u32) -> Kind {
        if i >= self.layers {
            return Kind::Mla;
        }
        let full = self.layers / self.group * self.group;
        if (i + 1) % self.group == 0 || i >= full {
            Kind::Mla
        } else {
            Kind::Kda
        }
    }

    /// Layer `i` has routed experts (the MTP layers always do).
    #[must_use]
    pub fn is_moe(&self, i: u32) -> bool {
        i >= self.dense_layers
    }

    #[must_use]
    pub fn count_kind(&self, k: Kind) -> u32 {
        (0..self.layers).filter(|&i| self.kind(i) == k).count() as u32
    }

    /// MLA's query and key head width: nope then rope.
    #[must_use]
    pub fn qk_dim(&self) -> u32 {
        self.nope + self.rope_dim
    }

    /// MLA's softmax scale, `qk_head_dim^-0.5`.
    #[must_use]
    pub fn sm_scale(&self) -> f32 {
        (1.0 / f64::from(self.qk_dim()).sqrt()) as f32
    }

    #[must_use]
    pub fn groups(&self) -> Groups {
        Groups {
            n: self.n_group,
            keep: self.topk_group,
        }
    }

    /// Layer `i`'s SwiGLU clamps, 0 for none.
    #[must_use]
    pub fn layer_limits(&self, i: u32) -> Limits {
        if i >= self.layers || !self.is_moe(i) {
            return Limits::default();
        }
        Limits {
            routed: self.expert_limit[i as usize],
            shared: self.shared_limit[i as usize],
            dense: 0.0,
        }
    }

    #[must_use]
    pub fn plain(&self, i: usize) -> &[u8] {
        let lo = if i == 0 {
            0
        } else {
            usize::from(self.plain_ends[i - 1])
        };
        &self.plain_text[lo..usize::from(self.plain_ends[i])]
    }

    /// A linear module the exception list leaves in bf16.
    #[must_use]
    pub fn unconverted(&self, module: &str) -> bool {
        for i in 0..self.plain_n as usize {
            let p = String::from_utf8_lossy(self.plain(i));
            if p.contains('*') {
                if glob(&p, module) {
                    return true;
                }
                continue;
            }
            if module == p {
                return true;
            }
            if module.len() > p.len()
                && module.ends_with(&*p)
                && module.as_bytes()[module.len() - p.len() - 1] == b'.'
            {
                return true;
            }
        }
        false
    }

    #[must_use]
    pub fn format(&self, module: &str) -> Quant {
        if self.unconverted(module) {
            Quant::Bf16
        } else {
            self.quant
        }
    }

    #[must_use]
    pub fn scaled(&self, module: &str) -> bool {
        self.format(module) != Quant::Bf16
    }

    /// Group-limited routing shape for this config.
    #[must_use]
    pub fn route_shape(&self) -> route::Shape {
        route::Shape {
            experts: self.experts,
            topk: self.topk,
            n_group: self.n_group,
            topk_group: self.topk_group,
            scale: self.routed_scale,
        }
    }
}

/// `fnmatch` with `*` only (ModelOpt's ignore patterns): `*` takes any run of
/// characters, dots included.
///
/// Upstream: `config.zig:173  pub fn glob`.
#[must_use]
pub fn glob(pattern: &str, name: &str) -> bool {
    let Some(star) = pattern.find('*') else {
        return pattern == name;
    };
    if !name.starts_with(&pattern[..star]) {
        return false;
    }
    let rest = &pattern[star + 1..];
    (star..=name.len()).any(|at| glob(rest, &name[at..]))
}

/// Why `parse` refused the config, one sentence for the caller's log line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    buf: String,
}

impl Why {
    pub fn set(&mut self, text: impl Into<String>) {
        self.buf = text.into();
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.buf
    }
}

/// The config parser's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotLing,
    Unsupported,
    TooManyLayers,
    Mtp,
    Activation,
    Bias,
    KdaLora,
    KdaGate,
    NumericRange,
    RopeScaling,
    GateGranularity,
    ScoreFunction,
    Routing,
    LimitList,
    Width,
    TiedHead,
    Quant,
    Exl3,
    KdaGeometry,
    MlaGeometry,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotLing => "NotLing",
            Error::Unsupported => "Unsupported",
            Error::TooManyLayers => "TooManyLayers",
            Error::Mtp => "Mtp",
            Error::Activation => "Activation",
            Error::Bias => "Bias",
            Error::KdaLora => "KdaLora",
            Error::KdaGate => "KdaGate",
            Error::NumericRange => "NumericRange",
            Error::RopeScaling => "RopeScaling",
            Error::GateGranularity => "GateGranularity",
            Error::ScoreFunction => "ScoreFunction",
            Error::Routing => "Routing",
            Error::LimitList => "LimitList",
            Error::Width => "Width",
            Error::TiedHead => "TiedHead",
            Error::Quant => "Quant",
            Error::Exl3 => "Exl3",
            Error::KdaGeometry => "KdaGeometry",
            Error::MlaGeometry => "MlaGeometry",
        })
    }
}

impl std::error::Error for Error {}

const FIXED_BLOCK: u32 = 128;
const Q_LORA_WIDTHS: [u32; 4] = [256, 512, 1536, 4096];
const NORM_WIDTHS: [u32; 3] = [512, 1536, 4096];

fn get<'a>(
    o: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<&'a serde_json::Value, Error> {
    o.get(key).ok_or_else(|| {
        why.set(format!("config.json has no {key}"));
        Error::BadConfig
    })
}

fn int(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<u32, Error> {
    match get(o, key, why)?.as_i64() {
        Some(v) if (0..=i64::from(u32::MAX)).contains(&v) => Ok(v as u32),
        _ => {
            why.set(format!("config.json's {key} is not a whole number"));
            Err(Error::BadConfig)
        }
    }
}

fn number(v: &serde_json::Value) -> Option<f64> {
    v.as_f64()
}

fn float(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    why: &mut Why,
) -> Result<f64, Error> {
    number(get(o, key, why)?).ok_or_else(|| {
        why.set(format!("config.json's {key} is not a number"));
        Error::BadConfig
    })
}

fn finite_f32(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    positive: bool,
    why: &mut Why,
) -> Result<f32, Error> {
    let x = float(o, key, why)?;
    let narrowed = x as f32;
    if !narrowed.is_finite() || (positive && narrowed <= 0.0) {
        why.set(format!(
            "{key} must be finite in F32{}",
            if positive { " and positive" } else { "" }
        ));
        return Err(Error::NumericRange);
    }
    Ok(narrowed)
}

fn flag(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: bool,
    why: &mut Why,
) -> Result<bool, Error> {
    let Some(v) = o.get(key) else {
        return Ok(default);
    };
    v.as_bool().ok_or_else(|| {
        why.set(format!("config.json's {key} is not true or false"));
        Error::BadConfig
    })
}

fn text<'a>(o: &'a serde_json::Map<String, serde_json::Value>, key: &str) -> Option<&'a str> {
    o.get(key).and_then(serde_json::Value::as_str)
}

fn must(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    want: &str,
    err: Error,
    why: &mut Why,
) -> Result<(), Error> {
    let Some(v) = o.get(key) else {
        return Ok(());
    };
    if v.is_null() || v.as_str() == Some(want) {
        return Ok(());
    }
    why.set(format!(
        "{key} must be \"{want}\": the engine runs no other"
    ));
    Err(err)
}

fn limits(
    o: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    layers: u32,
    out: &mut [f32; MAX_LAYERS],
    why: &mut Why,
) -> Result<(), Error> {
    out.fill(0.0);
    let Some(v) = o.get(key) else {
        return Ok(());
    };
    if v.is_null() {
        return Ok(());
    }
    let Some(items) = v.as_array() else {
        why.set(format!("{key} has 0 entries for {layers} layers"));
        return Err(Error::LimitList);
    };
    if items.len() != layers as usize {
        why.set(format!("{key} has {} entries for {layers} layers", items.len()));
        return Err(Error::LimitList);
    }
    for (i, e) in items.iter().enumerate() {
        let x = if e.is_null() {
            0.0
        } else {
            number(e).unwrap_or(-1.0)
        };
        if x < 0.0 || !x.is_finite() {
            why.set(format!(
                "{key}[{i}] is not a limit (0 for none, else positive)"
            ));
            return Err(Error::LimitList);
        }
        out[i] = x as f32;
    }
    Ok(())
}

fn exceptions(
    v: Option<&serde_json::Value>,
    c: &mut Config,
    why: &mut Why,
) -> Result<(), Error> {
    let Some(v) = v else {
        return Ok(());
    };
    let Some(items) = v.as_array() else {
        return Ok(());
    };
    let mut at = if c.plain_n == 0 {
        0usize
    } else {
        usize::from(c.plain_ends[c.plain_n as usize - 1])
    };
    for m in items {
        let Some(s) = m.as_str() else {
            why.set("the quantization's exception list holds more than the loader keeps");
            return Err(Error::Quant);
        };
        if c.plain_n as usize == c.plain_ends.len()
            || at + s.len() > c.plain_text.len()
        {
            why.set("the quantization's exception list holds more than the loader keeps");
            return Err(Error::Quant);
        }
        c.plain_text[at..at + s.len()].copy_from_slice(s.as_bytes());
        at += s.len();
        c.plain_ends[c.plain_n as usize] = u16::try_from(at).map_err(|_| Error::Quant)?;
        c.plain_n += 1;
    }
    Ok(())
}

fn fp8_block(
    q: &serde_json::Map<String, serde_json::Value>,
    c: &mut Config,
    why: &mut Why,
) -> Result<(), Error> {
    let b128 = q.get("weight_block_size").and_then(serde_json::Value::as_array).is_some_and(|a| {
        a.len() == 2
            && a[0].as_i64() == Some(128)
            && a[1].as_i64() == Some(128)
    });
    if !b128
        || text(q, "fmt").unwrap_or("e4m3") != "e4m3"
        || text(q, "activation_scheme").unwrap_or("dynamic") != "dynamic"
    {
        why.set(
            "quantization fp8: the loader reads FP8 e4m3 in 128x128 blocks with dynamic activations",
        );
        return Err(Error::Quant);
    }
    c.quant = Quant::Fp8Block128;
    exceptions(q.get("modules_to_not_convert"), c, why)
}

fn groups16(why: &mut Why) -> Error {
    why.set("ModelOpt NVFP4 with weights other than 4-bit in groups of 16");
    Error::Quant
}

fn modelopt(
    q: &serde_json::Map<String, serde_json::Value>,
    c: &mut Config,
    why: &mut Why,
) -> Result<(), Error> {
    let algo = text(q, "quant_algo").unwrap_or("");
    if !algo.eq_ignore_ascii_case("NVFP4") {
        why.set(format!(
            "ModelOpt {}: the loader reads ModelOpt NVFP4 (e2m1 in groups of 16)",
            if algo.is_empty() {
                "without quant_algo"
            } else {
                algo
            }
        ));
        return Err(Error::Quant);
    }
    if let Some(v) = q.get("group_size") {
        if v.as_i64() != Some(16) {
            return Err(groups16(why));
        }
    }
    if let Some(g) = q.get("config_groups").and_then(serde_json::Value::as_object) {
        for e in g.values() {
            let Some(w) = e.as_object().and_then(|x| x.get("weights")).and_then(|x| x.as_object())
            else {
                return Err(groups16(why));
            };
            let bits = w.get("num_bits").and_then(serde_json::Value::as_i64);
            let size = w.get("group_size").and_then(serde_json::Value::as_i64);
            if bits != Some(4) || size != Some(16) {
                return Err(groups16(why));
            }
        }
    }
    c.quant = Quant::Nvfp4;
    for key in ["ignore", "exclude_modules", "modules_to_not_convert"] {
        exceptions(q.get(key), c, why)?;
    }
    Ok(())
}

fn quantization(
    o: &serde_json::Map<String, serde_json::Value>,
    c: &mut Config,
    why: &mut Why,
) -> Result<(), Error> {
    c.quant = Quant::Bf16;
    c.plain_n = 0;
    let Some(qv) = o.get("quantization_config") else {
        return Ok(());
    };
    if qv.is_null() {
        return Ok(());
    }
    let Some(q) = qv.as_object() else {
        why.set("quantization_config is not an object");
        return Err(Error::Quant);
    };
    let method = text(q, "quant_method").unwrap_or("");
    if method == "fp8" {
        return fp8_block(q, c, why);
    }
    if method.eq_ignore_ascii_case("modelopt") {
        return modelopt(q, c, why);
    }
    if method.eq_ignore_ascii_case("exl3") {
        why.set(
            "EXL3: Ling's EXL3 weights need the shared EXL3 module (tracker #832), not this loader yet",
        );
        return Err(Error::Exl3);
    }
    why.set(format!(
        "quantization {}: the loader reads bf16, FP8 128x128 blocks or ModelOpt NVFP4",
        if method.is_empty() {
            "without quant_method"
        } else {
            method
        }
    ));
    Err(Error::Quant)
}

fn tokens(
    o: &serde_json::Map<String, serde_json::Value>,
    c: &mut Config,
    why: &mut Why,
) -> Result<(), Error> {
    c.eos_n = 0;
    let v = get(o, "eos_token_id", why)?;
    let items: Vec<&serde_json::Value> = if let Some(a) = v.as_array() {
        a.iter().collect()
    } else {
        vec![v]
    };
    if items.is_empty() || items.len() > c.eos.len() {
        why.set(format!(
            "eos_token_id holds {} ids, the engine stops on 1 to {}",
            items.len(),
            c.eos.len()
        ));
        return Err(Error::BadConfig);
    }
    for e in items {
        let n = e.as_i64();
        if n.is_none() || !(0..i64::from(c.vocab)).contains(&n.unwrap()) {
            why.set(format!(
                "eos_token_id is not a token of the {}-token vocabulary",
                c.vocab
            ));
            return Err(Error::BadConfig);
        }
        c.eos[c.eos_n as usize] = n.unwrap() as u32;
        c.eos_n += 1;
    }
    c.bos = None;
    if let Some(b) = o.get("bos_token_id") {
        if let Some(n) = b.as_i64() {
            if (0..i64::from(c.vocab)).contains(&n) {
                c.bos = Some(n as u32);
            }
        }
    }
    Ok(())
}

fn geometry(
    o: &serde_json::Map<String, serde_json::Value>,
    c: &Config,
    why: &mut Why,
) -> Result<(), Error> {
    if c.kda_dim != FIXED_KDA_DIM {
        why.set(format!(
            "head_dim {}: the KDA kernels take {FIXED_KDA_DIM}-wide heads",
            c.kda_dim
        ));
        return Err(Error::KdaGeometry);
    }
    if c.conv != FIXED_CONV {
        why.set(format!(
            "short_conv_kernel_size {}: the KDA kernels take {FIXED_CONV} taps",
            c.conv
        ));
        return Err(Error::KdaGeometry);
    }
    let kv_heads = if o.get("num_key_value_heads").is_some() {
        int(o, "num_key_value_heads", why)?
    } else {
        c.kda_heads
    };
    if c.kda_heads == 0 || kv_heads != c.kda_heads {
        why.set(format!(
            "{} attention heads, {kv_heads} key/value heads: the engine runs one key/value head per query head",
            c.kda_heads
        ));
        return Err(Error::KdaGeometry);
    }
    for (key, got, want) in [
        ("kv_lora_rank", c.kv_lora, FIXED_KV_LORA),
        ("qk_nope_head_dim", c.nope, FIXED_NOPE),
        ("v_head_dim", c.v_dim, FIXED_V_DIM),
        ("qk_rope_head_dim", c.rope_dim, FIXED_ROPE),
    ] {
        if got != want {
            why.set(format!("{key} {got}: the MLA kernels take {want}"));
            return Err(Error::MlaGeometry);
        }
    }
    if c.rope_style != RopeStyle::Gptj {
        why.set("rope_interleave false: the MLA rope kernel pairs adjacent columns (GPT-J) only");
        return Err(Error::MlaGeometry);
    }
    if c.q_lora != 0 && !Q_LORA_WIDTHS.contains(&c.q_lora) {
        why.set(format!(
            "q_lora_rank {}: q_a_layernorm runs at 256, 512, 1536 or 4096",
            c.q_lora
        ));
        return Err(Error::MlaGeometry);
    }
    if !NORM_WIDTHS.contains(&c.hidden) {
        why.set(format!(
            "hidden_size {}: the norms and the router run at 512, 1536 or 4096",
            c.hidden
        ));
        return Err(Error::Width);
    }
    for (name, w, active) in [
        ("intermediate_size", c.dense_inter, c.dense_layers > 0),
        ("moe_intermediate_size", c.moe_inter, true),
        ("the shared expert's width", c.shared_inter, c.shared_inter > 0),
    ] {
        if active && (w == 0 || w % FIXED_BLOCK != 0) {
            why.set(format!(
                "{name} {w}: the projections and experts take whole blocks of {FIXED_BLOCK}"
            ));
            return Err(Error::Width);
        }
    }
    if c.tie {
        why.set("tie_word_embeddings: the engine reads its own lm_head");
        return Err(Error::TiedHead);
    }
    Ok(())
}

#[allow(clippy::field_reassign_with_default)]
fn parse_config(
    json: &[u8],
    why: &mut Why,
) -> Result<Config, Error> {
    let doc: serde_json::Value = serde_json::from_slice(json).map_err(|_| {
        why.set("config.json is not JSON");
        Error::BadConfig
    })?;
    let Some(o) = doc.as_object() else {
        return Err(Error::BadConfig);
    };
    let ling = o
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|a| {
            a.len() == 1 && a[0].as_str() == Some("BailingMoeV3ForCausalLM")
        });
    if !ling || text(o, "model_type").unwrap_or("") != "bailing_hybrid" {
        why.set(
            "not a Ling-3.1 checkpoint: architectures BailingMoeV3ForCausalLM, model_type bailing_hybrid",
        );
        return Err(Error::NotLing);
    }
    let mut c = Config::default();
    c.hidden = int(o, "hidden_size", why)?;
    c.layers = int(o, "num_hidden_layers", why)?;
    c.vocab = int(o, "vocab_size", why)?;
    c.eps = finite_f32(o, "rms_norm_eps", true, why)?;
    c.group = int(o, "layer_group_size", why)?;
    c.dense_layers = int(o, "first_k_dense_replace", why)?;
    c.dense_inter = int(o, "intermediate_size", why)?;
    c.mtp = if o.get("num_nextn_predict_layers").is_some() {
        int(o, "num_nextn_predict_layers", why)?
    } else {
        0
    };
    if c.layers == 0
        || c.group == 0
        || c.dense_layers > c.layers
        || c.hidden == 0
        || c.vocab == 0
    {
        why.set(format!(
            "{} layers in groups of {}, {} dense: not a layer schedule",
            c.layers, c.group, c.dense_layers
        ));
        return Err(Error::BadConfig);
    }
    if c.layers as usize > MAX_LAYERS
        || c.mtp as usize > MAX_LAYERS - c.layers as usize
    {
        why.set(format!(
            "{} layers and {} MTP layers: the loader holds {MAX_LAYERS}",
            c.layers, c.mtp
        ));
        return Err(Error::TooManyLayers);
    }
    if c.mtp > 1 || flag(o, "mtp_use_kda", false, why)? {
        why.set("MTP: the engine runs one MLA MTP layer");
        return Err(Error::Mtp);
    }
    must(o, "hidden_act", "silu", Error::Activation, why)?;
    if flag(o, "use_qkv_bias", false, why)? || flag(o, "use_bias", false, why)? {
        why.set("use_qkv_bias/use_bias: the engine's projections have no bias");
        return Err(Error::Bias);
    }
    if !flag(o, "no_kda_lora", false, why)? || flag(o, "use_kda_lora", false, why)? {
        why.set("no_kda_lora must be true: the engine runs full-rank f_proj and g_proj");
        return Err(Error::KdaLora);
    }
    c.kda_heads = int(o, "num_attention_heads", why)?;
    c.kda_dim = int(o, "head_dim", why)?;
    c.conv = int(o, "short_conv_kernel_size", why)?;
    if !flag(o, "kda_safe_gate", false, why)? || o.get("kda_lower_bound").is_none() {
        why.set("kda_safe_gate with a kda_lower_bound: the engine's KDA gate is the safe one");
        return Err(Error::KdaGate);
    }
    c.lower_bound = finite_f32(o, "kda_lower_bound", false, why)?;
    c.mla_heads = c.kda_heads;
    let ql = o.get("q_lora_rank");
    c.q_lora = match ql {
        None | Some(serde_json::Value::Null) => 0,
        Some(_) => int(o, "q_lora_rank", why)?,
    };
    c.kv_lora = int(o, "kv_lora_rank", why)?;
    c.nope = int(o, "qk_nope_head_dim", why)?;
    c.rope_dim = int(o, "qk_rope_head_dim", why)?;
    c.v_dim = int(o, "v_head_dim", why)?;
    c.rope_theta = float(o, "rope_theta", why)?;
    if !c.rope_theta.is_finite() || c.rope_theta <= 0.0 {
        why.set("rope_theta must be finite and positive");
        return Err(Error::NumericRange);
    }
    c.rope_style = if flag(o, "rope_interleave", true, why)? {
        RopeStyle::Gptj
    } else {
        RopeStyle::Neox
    };
    if o.get("rope_scaling").is_some_and(|r| !r.is_null()) {
        why.set("rope_scaling: the engine's MLA has plain rope only");
        return Err(Error::RopeScaling);
    }
    let gate = o.get("gated_attention_proj_granularity_type");
    c.head_gate = gate.and_then(serde_json::Value::as_str) == Some("head_wise");
    if gate.is_some_and(|g| !g.is_null()) && !c.head_gate {
        why.set(format!(
            "gated_attention_proj_granularity_type {}: the engine gates MLA per head or not at all",
            gate.and_then(serde_json::Value::as_str).unwrap_or("?")
        ));
        return Err(Error::GateGranularity);
    }
    must(o, "score_function", "sigmoid", Error::ScoreFunction, why)?;
    must(o, "scoring_func", "sigmoid", Error::ScoreFunction, why)?;
    must(o, "topk_method", "noaux_tc", Error::Routing, why)?;
    c.experts = int(o, "num_experts", why)?;
    c.topk = int(o, "num_experts_per_tok", why)?;
    c.n_group = if o.get("n_group").is_some() {
        int(o, "n_group", why)?
    } else {
        1
    };
    c.topk_group = if o.get("topk_group").is_some() {
        int(o, "topk_group", why)?
    } else {
        1
    };
    c.routed_scale = if o.get("routed_scaling_factor").is_some() {
        finite_f32(o, "routed_scaling_factor", true, why)?
    } else {
        1.0
    };
    c.norm_topk = flag(o, "norm_topk_prob", true, why)?;
    if !c.norm_topk {
        why.set("norm_topk_prob must be true: the routed weights are renormalized over the top-k");
        return Err(Error::Routing);
    }
    c.expert_bias = flag(o, "moe_router_enable_expert_bias", true, why)?;
    let shape = route::Shape {
        experts: c.experts,
        topk: c.topk,
        n_group: c.n_group,
        topk_group: c.topk_group,
        scale: 1.0,
    };
    if let Err(e) = shape.check() {
        match e {
            route::Error::Bounds => why.set(format!(
                "routing {} of {} experts in {} groups keeping {}: past glue.select's bounds",
                c.topk, c.experts, c.n_group, c.topk_group
            )),
            route::Error::GroupOfOne => why.set(format!(
                "{} groups of {} experts: HF scores a group by its best two, so groups hold two or more",
                c.n_group,
                c.experts / c.n_group.max(1)
            )),
            route::Error::OnePick => why.set(
                "num_experts_per_tok 1: HF leaves one pick's weight unnormalized, the kernel normalizes it",
            ),
            route::Error::InfiniteBiasPair => unreachable!(),
        }
        return Err(Error::Routing);
    }
    c.moe_inter = int(o, "moe_intermediate_size", why)?;
    let shared_n = match o.get("num_shared_experts") {
        None | Some(serde_json::Value::Null) => 0,
        Some(_) => int(o, "num_shared_experts", why)?,
    };
    let shared_w = if o.get("moe_shared_expert_intermediate_size").is_some() {
        int(o, "moe_shared_expert_intermediate_size", why)?
    } else {
        c.moe_inter
    };
    c.shared_inter = shared_n.checked_mul(shared_w).ok_or_else(|| {
        why.set("the shared expert's width exceeds the projection size limit");
        Error::Width
    })?;
    limits(o, "expert_swiglu_limit_list", c.layers, &mut c.expert_limit, why)?;
    limits(
        o,
        "share_expert_swiglu_limit_list",
        c.layers,
        &mut c.shared_limit,
        why,
    )?;
    for i in 0..c.dense_layers as usize {
        if c.expert_limit[i] != 0.0 || c.shared_limit[i] != 0.0 {
            why.set(format!(
                "layer {i} is dense with a SwiGLU limit: neither list says which a dense MLP takes"
            ));
            return Err(Error::LimitList);
        }
    }
    c.tie = flag(o, "tie_word_embeddings", false, why)?;
    tokens(o, &mut c, why)?;
    geometry(o, &c, why)?;
    quantization(o, &mut c, why)?;
    Ok(c)
}

/// `config.json` as the reference reads it.
///
/// Upstream: `config.zig:351  pub fn parse`.
///
/// # Errors
/// The named refusal, with its sentence in `why`.
pub fn parse(json: &[u8], why: &mut Why) -> Result<Config, Error> {
    parse_config(json, why)
}

/// `parse` with ModelOpt's `hf_quant_config.json` beside it: its NVFP4 block
/// when `config.json` has no `quantization_config`.
///
/// Upstream: `config.zig:359  pub fn parseWith`.
///
/// # Errors
/// The named refusal, with its sentence in `why`.
pub fn parse_with(
    json: &[u8],
    hf_quant: Option<&[u8]>,
    why: &mut Why,
) -> Result<Config, Error> {
    let mut c = parse_config(json, why)?;
    let Some(extra) = hf_quant else {
        return Ok(c);
    };
    if c.quant != Quant::Bf16 || c.plain_n != 0 {
        return Ok(c);
    }
    let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(extra) else {
        why.set("hf_quant_config.json is not JSON");
        return Err(Error::Quant);
    };
    let Some(q) = parsed
        .as_object()
        .and_then(|o| o.get("quantization"))
        .and_then(serde_json::Value::as_object)
    else {
        why.set("hf_quant_config.json has no quantization block");
        return Err(Error::Quant);
    };
    modelopt(q, &mut c, why)?;
    Ok(c)
}
