//! GigaChat 4's shape from config.json (model_type gigachat4), refusing every
//! layout the engine does not run.
//!
//! Port of `zig/src/families/gigachat4/config.zig` (346 lines).

use serde_json::{Map, Value};

/// The decoder-layer bound of the plan tables.
pub const MAX_LAYERS: usize = 128;
/// The routed-expert bound of the weight map.
pub const MAX_EXPERTS: u32 = 1024;
/// The widest dimension a config may give.
const MAX_DIM: u32 = 1 << 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotGigaChat4,
    Unsupported,
    Layout,
    Quant,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotGigaChat4 => "NotGigaChat4",
            Error::Unsupported => "Unsupported",
            Error::Layout => "Layout",
            Error::Quant => "Quant",
        })
    }
}

impl std::error::Error for Error {}

/// The refusal buffer (upstream `fields.Problem`, 256 bytes, cut not refused).
#[derive(Clone, Debug)]
pub struct Problem {
    bytes: [u8; 256],
    len: usize,
}

impl Default for Problem {
    fn default() -> Self {
        Problem {
            bytes: [0; 256],
            len: 0,
        }
    }
}

impl Problem {
    /// Upstream: `config_fields.zig  pub fn text`.
    pub fn text(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

fn say(p: &mut Problem, text: &str) {
    let mut n = text.len().min(p.bytes.len());
    while n > 0 && !text.is_char_boundary(n) {
        n -= 1;
    }
    p.bytes[..n].copy_from_slice(&text.as_bytes()[..n]);
    p.len = n;
}

fn refuse(p: &mut Problem, e: Error, text: impl AsRef<str>) -> Error {
    say(p, text.as_ref());
    e
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Fp8,
    Bf16,
}

/// The sparse-attention layers' multi-head latent attention (MLA).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mla {
    pub heads: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    pub nope: u32,
    pub rope: u32,
    pub value: u32,
}

/// The DSA indexer of each MLA layer outside dense_attention_layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexer {
    pub heads: u32,
    pub dim: u32,
    pub topk: u32,
    pub eps: f64,
}

/// The Gated DeltaNet layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaNet {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv: u32,
    pub gate_scale: f64,
    pub eps: f64,
}

/// Routed experts with one shared expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moe {
    pub experts: u32,
    pub topk: u32,
    pub inter: u32,
    pub shared: u32,
    pub dense_layers: u32,
    pub dense_inter: u32,
    pub scale: f64,
}

/// GatedNorm, the model-wide norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Norm {
    pub eps: f64,
    pub gating_weight: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub factor: f64,
    pub original: u32,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub max_context: u32,
    pub storage: Storage,
    pub full: [bool; MAX_LAYERS],
    pub dense_attention: [bool; MAX_LAYERS],
    pub mla: Mla,
    pub index: Indexer,
    pub delta: DeltaNet,
    pub moe: Moe,
    pub norm: Norm,
    pub rope: Rope,
    pub swiglu_limit: f64,
    pub softcap: f64,
    pub mtp_layers: u32,
}

impl Config {
    /// Upstream: `config.zig  pub fn isMla`.
    #[must_use]
    pub fn is_mla(&self, i: usize) -> bool {
        self.full[i]
    }

    /// Upstream: `config.zig  pub fn isDsa`.
    #[must_use]
    pub fn is_dsa(&self, i: usize) -> bool {
        self.full[i] && !self.dense_attention[i]
    }

    /// Upstream: `config.zig  pub fn isDense`.
    #[must_use]
    pub fn is_dense(&self, i: usize) -> bool {
        (i as u32) < self.moe.dense_layers
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Basis {
    Weights,
    Reference,
    Unread,
}

impl Basis {
    fn because(self) -> &'static str {
        match self {
            Basis::Weights => "the weight map follows it",
            Basis::Reference => "the reference code runs no other value here",
            Basis::Unread => "its meaning is not read yet, so the engine holds the release's value",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Want {
    Flag(bool),
    Text(&'static str),
    Int(i64),
    None,
}

#[derive(Clone, Copy, Debug)]
struct Pin {
    key: &'static str,
    want: Want,
    basis: Basis,
}

const PINS: &[Pin] = &[
    Pin { key: "norm_type", want: Want::Text("GatedNorm"), basis: Basis::Weights },
    Pin { key: "layernorm_type", want: Want::Text("pre_post"), basis: Basis::Weights },
    Pin { key: "linear_attention_type", want: Want::Text("GigaChat4GatedDeltaNet"), basis: Basis::Weights },
    Pin { key: "linear_use_short_conv", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "gated_attention", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "use_shared_expert_sigmoid", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "n_shared_experts", want: Want::Int(1), basis: Basis::Weights },
    Pin { key: "num_krope_heads", want: Want::Int(1), basis: Basis::Weights },
    Pin { key: "num_nextn_predict_layers", want: Want::Int(1), basis: Basis::Weights },
    Pin { key: "nextn_is_linear", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "tie_word_embeddings", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "attention_bias", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "dtype", want: Want::Text("bfloat16"), basis: Basis::Weights },
    Pin { key: "linear_gating_type", want: Want::Text("gated_rmsnorm_sigmoid"), basis: Basis::Reference },
    Pin { key: "use_mla_scaling_factor", want: Want::Flag(true), basis: Basis::Reference },
    Pin { key: "rope_interleave", want: Want::Flag(true), basis: Basis::Reference },
    Pin { key: "hidden_act", want: Want::Text("silu"), basis: Basis::Reference },
    Pin { key: "n_group", want: Want::Int(1), basis: Basis::Reference },
    Pin { key: "topk_group", want: Want::Int(1), basis: Basis::Reference },
    Pin { key: "norm_topk_prob", want: Want::Flag(true), basis: Basis::Reference },
    Pin { key: "nextn_is_sparse", want: Want::Flag(false), basis: Basis::Unread },
    Pin { key: "indexer_rotate_activation_enabled", want: Want::None, basis: Basis::Unread },
];

const DEFAULTS: &[(&str, &str)] = &[
    ("indexer_norm_type", "LlamaRMSNorm"),
    ("attention_type", "LlamaLatentSparseAttention"),
];

const BF16_MODULES: &[&str] = &[
    "lm_head",
    "embed_tokens",
    "shared_head.head",
    "mlp.gate.weight",
    "eh_proj",
    "self_attn.A_log",
    "self_attn.conv1d",
    "self_attn.dt_bias",
    "self_attn.in_proj_ba",
    "self_attn.norm.weight",
    "self_attn.gate_proj",
    "gate_up_projection",
    "gate_down_projection",
    "shared_expert_sigmoid",
    "indexer.wk",
    "indexer.weights_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "mlp.shared_experts",
];

struct Reader<'a> {
    object: &'a Map<String, Value>,
    source: &'a str,
    problem: &'a mut Problem,
}

impl<'a> Reader<'a> {
    fn value(&mut self, key: &str) -> Result<Value, Error> {
        match self.object.get(key) {
            Some(v) => Ok(v.clone()),
            None => Err(refuse(
                self.problem,
                Error::BadConfig,
                format!("{}: {key} is missing", self.source),
            )),
        }
    }

    fn required_int<T: TryFrom<i64>>(&mut self, key: &str, min: i64, max: i64) -> Result<T, Error> {
        let v = self.value(key)?;
        let Some(n) = v.as_i64() else {
            return Err(refuse(
                self.problem,
                Error::BadConfig,
                format!("{}: {key} is not an integer", self.source),
            ));
        };
        if n < min || n > max {
            return Err(refuse(
                self.problem,
                Error::BadConfig,
                format!("{}: {key} is {n}, outside {min}..{max}", self.source),
            ));
        }
        T::try_from(n).map_err(|_| {
            refuse(
                self.problem,
                Error::BadConfig,
                format!("{}: {key} is {n}, past the type's range", self.source),
            )
        })
    }

    fn required_float(&mut self, key: &str) -> Result<f64, Error> {
        let v = self.value(key)?;
        match v {
            Value::Number(n) => n.as_f64().ok_or_else(|| {
                refuse(
                    self.problem,
                    Error::BadConfig,
                    format!("{}: {key} is not a number", self.source),
                )
            }),
            _ => Err(refuse(
                self.problem,
                Error::BadConfig,
                format!("{}: {key} is not a number", self.source),
            )),
        }
    }

    fn optional_float(&mut self, key: &str) -> Result<Option<f64>, Error> {
        let Some(v) = self.object.get(key).cloned() else {
            return Ok(None);
        };
        if v.is_null() {
            return Ok(None);
        }
        match v {
            Value::Number(n) => Ok(n.as_f64()),
            _ => Err(refuse(
                self.problem,
                Error::BadConfig,
                format!("{}: {key} is not a number", self.source),
            )),
        }
    }
}

fn pinned(r: &mut Reader<'_>, pin: Pin) -> Result<(), Error> {
    let v = r.value(pin.key)?;
    let same = match pin.want {
        Want::Flag(b) => matches!(v, Value::Bool(x) if x == b),
        Want::Text(s) => matches!(&v, Value::String(x) if x == s),
        Want::Int(n) => v.as_i64() == Some(n),
        Want::None => v.is_null(),
    };
    if same {
        return Ok(());
    }
    let why = pin.basis.because();
    let p = &mut *r.problem;
    Err(match pin.want {
        Want::Flag(b) => refuse(
            p,
            Error::Unsupported,
            format!("config.json: {} must be {b}: {why}", pin.key),
        ),
        Want::Text(s) => refuse(
            p,
            Error::Unsupported,
            format!("config.json: {} must be \"{s}\": {why}", pin.key),
        ),
        Want::Int(n) => refuse(
            p,
            Error::Unsupported,
            format!("config.json: {} must be {n}: {why}", pin.key),
        ),
        Want::None => refuse(
            p,
            Error::Unsupported,
            format!("config.json: {} must be null: {why}", pin.key),
        ),
    })
}

fn uint(r: &mut Reader<'_>, key: &str) -> Result<u32, Error> {
    r.required_int::<u32>(key, 1, i64::from(MAX_DIM))
}

fn positive(r: &mut Reader<'_>, key: &str) -> Result<f64, Error> {
    let x = r.required_float(key)?;
    if x <= 0.0 {
        let source = r.source.to_string();
        return Err(refuse(
            r.problem,
            Error::BadConfig,
            format!("{source}: {key} is {x}, not positive"),
        ));
    }
    Ok(x)
}

fn object(r: &mut Reader<'_>, key: &str) -> Result<Map<String, Value>, Error> {
    match r.value(key)? {
        Value::Object(o) => Ok(o),
        _ => Err(refuse(
            r.problem,
            Error::BadConfig,
            format!("{}: {key} is not an object", r.source),
        )),
    }
}

fn text_of<'a>(o: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    o.get(key).and_then(Value::as_str)
}

fn text<'a>(r: &mut Reader<'a>, key: &str) -> Result<String, Error> {
    match r.value(key)? {
        Value::String(s) => Ok(s),
        _ => Err(refuse(
            r.problem,
            Error::BadConfig,
            format!("{}: {key} is not a string", r.source),
        )),
    }
}

fn layer_set(
    r: &mut Reader<'_>,
    key: &str,
    layers: u32,
    empty_ok: bool,
    out: &mut [bool; MAX_LAYERS],
) -> Result<u32, Error> {
    *out = [false; MAX_LAYERS];
    let v = r.value(key)?;
    let Some(items) = v.as_array() else {
        return Err(refuse(
            r.problem,
            Error::Layout,
            format!("config.json: {key} must list layers"),
        ));
    };
    if items.is_empty() && !empty_ok {
        return Err(refuse(
            r.problem,
            Error::Layout,
            format!("config.json: {key} must list layers"),
        ));
    }
    for e in items {
        let Some(n) = e.as_i64() else {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!("config.json: {key} names a layer past the {layers} layers"),
            ));
        };
        if n < 0 || n >= i64::from(layers) {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!("config.json: {key} names a layer past the {layers} layers"),
            ));
        }
        let i = n as usize;
        if out[i] {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!("config.json: {key} names layer {i} twice"),
            ));
        }
        out[i] = true;
    }
    Ok(items.len() as u32)
}

fn storage(r: &mut Reader<'_>) -> Result<Storage, Error> {
    let Some(v) = r.object.get("quantization_config").cloned() else {
        return Ok(Storage::Bf16);
    };
    let Value::Object(qo) = v else {
        return Err(refuse(
            r.problem,
            Error::Quant,
            "config.json: quantization_config is not an object",
        ));
    };
    let fp8 = text_of(&qo, "quant_method") == Some("fp8")
        && text_of(&qo, "fmt") == Some("e4m3")
        && text_of(&qo, "activation_scheme") == Some("dynamic");
    let square = matches!(
        qo.get("weight_block_size"),
        Some(Value::Array(a))
            if a.len() == 2 && a.iter().all(|b| b.as_i64() == Some(128))
    );
    if !fp8 || !square {
        return Err(refuse(
            r.problem,
            Error::Quant,
            "quantization_config: the loader reads FP8 E4M3 in 128x128 blocks with dynamic activations",
        ));
    }
    let ignored_same = matches!(
        qo.get("ignored_layers"),
        Some(Value::Array(a))
            if a.len() == BF16_MODULES.len()
                && a.iter().zip(BF16_MODULES).all(|(e, m)| e.as_str() == Some(*m))
    );
    if !ignored_same {
        return Err(refuse(
            r.problem,
            Error::Quant,
            "quantization_config: ignored_layers must be the release's 20 BF16 modules: the weight map follows it",
        ));
    }
    Ok(Storage::Fp8)
}

fn mla(r: &mut Reader<'_>) -> Result<Mla, Error> {
    let m = Mla {
        heads: uint(r, "num_attention_heads")?,
        q_lora: uint(r, "q_lora_rank")?,
        kv_lora: uint(r, "kv_lora_rank")?,
        nope: uint(r, "qk_nope_head_dim")?,
        rope: uint(r, "qk_rope_head_dim")?,
        value: uint(r, "v_head_dim")?,
    };
    if uint(r, "num_key_value_heads")? != m.heads {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: MLA layers need as many key/value heads as query heads",
        ));
    }
    if uint(r, "qk_head_dim")? != m.nope.saturating_add(m.rope) || uint(r, "head_dim")? != m.rope {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: qk_head_dim must be qk_nope + qk_rope and head_dim qk_rope",
        ));
    }
    Ok(m)
}

fn delta(r: &mut Reader<'_>, eps: f64) -> Result<DeltaNet, Error> {
    let d = DeltaNet {
        key_heads: uint(r, "linear_num_key_heads")?,
        value_heads: uint(r, "linear_num_value_heads")?,
        key_dim: uint(r, "linear_key_head_dim")?,
        value_dim: uint(r, "linear_value_head_dim")?,
        conv: uint(r, "linear_conv_kernel_dim")?,
        gate_scale: positive(r, "linear_sigmoid_gate_scale")?,
        eps: match r.optional_float("linear_attn_o_norm_eps")? {
            Some(v) => v,
            None => eps,
        },
    };
    if d.value_heads % d.key_heads != 0 || d.conv < 2 || d.eps <= 0.0 {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: Gated DeltaNet value heads must split over key heads, a convolution of 2 or more, a positive eps",
        ));
    }
    Ok(d)
}

fn moe(r: &mut Reader<'_>, layers: u32) -> Result<Moe, Error> {
    let m = Moe {
        experts: uint(r, "n_routed_experts")?,
        topk: uint(r, "num_experts_per_tok")?,
        inter: uint(r, "moe_intermediate_size")?,
        shared: uint(r, "n_shared_experts")?,
        dense_layers: r.required_int::<u32>("first_k_dense_replace", 0, i64::from(layers))?,
        dense_inter: uint(r, "intermediate_size")?,
        scale: positive(r, "routed_scaling_factor")?,
    };
    if m.experts > MAX_EXPERTS {
        return Err(refuse(
            r.problem,
            Error::Layout,
            format!(
                "config.json: n_routed_experts must not exceed {MAX_EXPERTS} for the bounded weight map"
            ),
        ));
    }
    if m.topk > m.experts {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: num_experts_per_tok exceeds n_routed_experts",
        ));
    }
    Ok(m)
}

fn rope(r: &mut Reader<'_>) -> Result<Rope, Error> {
    let y_obj = object(r, "rope_scaling")?;
    let kind = text_of(&y_obj, "rope_type")
        .or_else(|| text_of(&y_obj, "type"))
        .unwrap_or("");
    if kind != "yarn" {
        return Err(refuse(
            r.problem,
            Error::Unsupported,
            "config.json rope_scaling: type must be \"yarn\"",
        ));
    }
    let theta = positive(r, "rope_theta")?;
    let mut y = Reader {
        object: &y_obj,
        source: "config.json rope_scaling",
        problem: r.problem,
    };
    Ok(Rope {
        theta,
        factor: positive(&mut y, "factor")?,
        original: uint(&mut y, "original_max_position_embeddings")?,
        beta_fast: positive(&mut y, "beta_fast")?,
        beta_slow: positive(&mut y, "beta_slow")?,
        mscale: positive(&mut y, "mscale")?,
        mscale_all_dim: positive(&mut y, "mscale_all_dim")?,
    })
}

fn indexer(r: &mut Reader<'_>, m: Mla) -> Result<Indexer, Error> {
    let x = Indexer {
        heads: uint(r, "index_n_heads")?,
        dim: uint(r, "index_head_dim")?,
        topk: uint(r, "index_topk")?,
        eps: r.optional_float("indexer_norm_eps")?.unwrap_or(1e-6),
    };
    if x.dim < m.rope || x.eps <= 0.0 {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: index_head_dim must hold the qk_rope dims",
        ));
    }
    Ok(x)
}

/// config.json as the releases ship it; a refusal names its key in `p`.
///
/// Upstream: `config.zig  pub fn parse`.
pub fn parse(json: &str, p: &mut Problem) -> Result<Config, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| {
        refuse(p, Error::BadConfig, "config.json is not JSON")
    })?;
    let Value::Object(map) = doc else {
        return Err(refuse(p, Error::BadConfig, "config.json is not an object"));
    };
    let mut r = Reader {
        object: &map,
        source: "config.json",
        problem: p,
    };
    let named = matches!(
        map.get("architectures"),
        Some(Value::Array(a))
            if a.len() == 1 && a[0].as_str() == Some("GigaChat4ForCausalLM")
    );
    if !named || text_of(&map, "model_type") != Some("gigachat4") {
        return Err(refuse(
            p,
            Error::NotGigaChat4,
            "not a GigaChat 4 checkpoint: architectures GigaChat4ForCausalLM, model_type gigachat4",
        ));
    }
    for pin in PINS {
        pinned(&mut r, *pin)?;
    }
    for (key, want) in DEFAULTS {
        if let Some(v) = map.get(*key) {
            if v.as_str() != Some(*want) {
                return Err(refuse(
                    p,
                    Error::Unsupported,
                    format!(
                        "config.json: {key} must be \"{want}\" or absent: the reference default"
                    ),
                ));
            }
        }
    }
    let storage = storage(&mut r)?;
    let hidden = uint(&mut r, "hidden_size")?;
    let layers = uint(&mut r, "num_hidden_layers")?;
    if layers as usize > MAX_LAYERS {
        return Err(refuse(
            p,
            Error::Layout,
            format!("config.json: {layers} layers, the plan tables hold {MAX_LAYERS}"),
        ));
    }
    let vocab = uint(&mut r, "vocab_size")?;
    let max_context = r.required_int::<u32>("max_position_embeddings", 1, i64::from(u32::MAX))?;
    let norm = Norm {
        eps: positive(&mut r, "rms_norm_eps")?,
        gating_weight: positive(&mut r, "layernorm_gating_weight")?,
    };
    let mut full = [false; MAX_LAYERS];
    let mut dense_attention = [false; MAX_LAYERS];
    let _ = layer_set(&mut r, "full_attention_layers", layers, false, &mut full)?;
    let _ = layer_set(&mut r, "dense_attention_layers", layers, true, &mut dense_attention)?;
    for i in 0..layers as usize {
        if dense_attention[i] && !full[i] {
            return Err(refuse(
                p,
                Error::Layout,
                "config.json: dense_attention_layers must be a subset of full_attention_layers",
            ));
        }
    }
    let mla = mla(&mut r)?;
    let index = indexer(&mut r, mla)?;
    let delta = delta(&mut r, norm.eps)?;
    let moe = moe(&mut r, layers)?;
    let rope = rope(&mut r)?;
    let swiglu_limit = r.required_float("swiglu_limit")?;
    if swiglu_limit < 0.0 {
        return Err(refuse(p, Error::BadConfig, "config.json: swiglu_limit is negative"));
    }
    let softcap = r.optional_float("final_logit_softcapping")?.unwrap_or(0.0);
    if softcap < 0.0 {
        return Err(refuse(
            p,
            Error::BadConfig,
            "config.json: final_logit_softcapping is negative",
        ));
    }
    let _ = text(&mut r, "norm_type")?;
    Ok(Config {
        hidden,
        layers,
        vocab,
        max_context,
        storage,
        full,
        dense_attention,
        mla,
        index,
        delta,
        moe,
        norm,
        rope,
        swiglu_limit,
        softcap,
        mtp_layers: 1,
    })
}
