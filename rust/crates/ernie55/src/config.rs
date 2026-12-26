//! ERNIE 5.5's shape from config.json (ernie5_5_moe), refusing every layout
//! the engine does not run.
//!
//! Port of `zig/src/families/ernie5_5/config.zig` (303 lines).

use serde_json::Value;
use tensorfold_core::config_fields::{self, Object};

/// The most layers the plan tables hold (the release has 43).
pub const MAX_LAYERS: usize = 128;
/// The most target layers the draft head may tap (the release taps 3).
pub const MAX_TAPS: usize = 8;
/// The most routed experts the bounded host weight map holds (the release has 512).
pub const MAX_EXPERTS: u32 = 4096;

/// Upstream: `config.zig:6  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotErnie55,
    Unsupported,
    Layout,
    Quant,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotErnie55 => "NotErnie55",
            Error::Unsupported => "Unsupported",
            Error::Layout => "Layout",
            Error::Quant => "Quant",
        })
    }
}

impl std::error::Error for Error {}

/// The refusal buffer (upstream `config_fields.Problem`, 256 bytes, cut not refused).
#[derive(Clone, Debug)]
pub struct Problem {
    bytes: [u8; 256],
    len: usize,
}

impl Default for Problem {
    fn default() -> Problem {
        Problem {
            bytes: [0; 256],
            len: 0,
        }
    }
}

impl Problem {
    /// The refusal text (upstream `fields.Problem.text`).
    #[must_use]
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

/// The compressed-attention (HCA) layers: one key/value head shared by every
/// query head, output in groups.
///
/// Upstream: `config.zig:19  pub const Hca`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hca {
    pub heads: u32,
    pub head_dim: u32,
    pub nope: u32,
    pub rope: u32,
    pub q_lora: u32,
    pub o_groups: u32,
    pub o_lora: u32,
    pub window: u32,
}

/// The sparse-attention (DSA) layers' MLA heads.
///
/// Upstream: `config.zig:21  pub const Mla`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mla {
    pub heads: u32,
    pub q_lora: u32,
    pub kv_lora: u32,
    pub nope: u32,
    pub rope: u32,
    pub value: u32,
}

/// Upstream: `config.zig:22  pub const Indexer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexer {
    pub heads: u32,
    pub dim: u32,
    pub topk: u32,
}

/// Routed experts run in a latent space of `latent` wide; the shared expert
/// and the dense layers in the hidden width.
///
/// Upstream: `config.zig:24  pub const Moe`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moe {
    pub experts: u32,
    pub topk: u32,
    pub inter: u32,
    pub latent: u32,
    pub dense_layers: u32,
    pub dense_inter: u32,
    pub scale: f64,
}

/// Upstream: `config.zig:25  pub const HyperConnections`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperConnections {
    pub streams: u32,
    pub sinkhorn: u32,
    pub eps: f64,
}

/// Upstream: `config.zig:26  pub const Rope`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub compress_theta: f64,
    pub factor: f64,
    pub original: u32,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

/// The draft head bundled as `model.mtp.*`: its layers tap these target layers.
///
/// Upstream: `config.zig:27  pub const Dspark`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dspark {
    pub block: u32,
    pub rank: u32,
    pub noise_token: u32,
    pub taps: [u32; MAX_TAPS],
    pub taps_n: u32,
}

/// Upstream: `config.zig:29  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub max_context: u32,
    pub eps: f64,
    /// Per layer: a positive value is an HCA layer's compress ratio, zero or
    /// less marks a DSA layer.
    pub compress: [i32; MAX_LAYERS],
    pub hca: Hca,
    pub mla: Mla,
    pub index: Indexer,
    pub moe: Moe,
    pub hc: HyperConnections,
    pub rope: Rope,
    pub situ_beta: f64,
    pub situ_linear_beta: f64,
    pub dspark: Dspark,
}

impl Config {
    /// Upstream: `config.zig:43  pub fn isDsa`.
    #[must_use]
    pub fn is_dsa(&self, i: u32) -> bool {
        self.compress[i as usize] <= 0
    }

    /// Upstream: `config.zig:47  pub fn isDense`.
    #[must_use]
    pub fn is_dense(&self, i: u32) -> bool {
        i < self.moe.dense_layers
    }
}

/// Why a key is held to the release's value: the weight map follows it, the
/// vendor runs one value, or it is unread.
#[derive(Clone, Copy)]
enum Basis {
    Weights,
    Vendor,
    Unread,
}

enum Want {
    Flag(bool),
    Text(&'static str),
    Int(i64),
}

struct Pin {
    key: &'static str,
    want: Want,
    basis: Basis,
}

const PINS: [Pin; 38] = [
    Pin { key: "enable_hyper_connections", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "use_vha_attention", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "use_gated_attn", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "gated_attn_use_q_lora", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "add_full_attention_sink_bias", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "latent_moe_use_norm", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "gated_linear_unit", want: Want::Flag(true), basis: Basis::Weights },
    Pin { key: "moe_shared_expert_gate", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "n_shared_experts", want: Want::Int(1), basis: Basis::Weights },
    Pin { key: "tie_word_embeddings", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "attention_bias", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "use_bias", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "use_mla", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "multimax", want: Want::Text("lm_head"), basis: Basis::Weights },
    Pin { key: "num_nextn_predict_layers", want: Want::Int(0), basis: Basis::Weights },
    Pin { key: "use_dense_mtp", want: Want::Flag(false), basis: Basis::Weights },
    Pin { key: "moe_split_feature_routing", want: Want::Flag(true), basis: Basis::Vendor },
    Pin { key: "routed_scaling_factor_learnable", want: Want::Flag(true), basis: Basis::Vendor },
    Pin { key: "n_group", want: Want::Int(1), basis: Basis::Vendor },
    Pin { key: "topk_group", want: Want::Int(1), basis: Basis::Vendor },
    Pin { key: "scoring_func", want: Want::Text("sigmoid"), basis: Basis::Vendor },
    Pin { key: "gated_attn_act", want: Want::Text("sigmoid"), basis: Basis::Vendor },
    Pin { key: "use_fast_hadamard", want: Want::Flag(true), basis: Basis::Vendor },
    Pin { key: "hidden_act", want: Want::Text("situ"), basis: Basis::Vendor },
    Pin { key: "norm_topk_prob", want: Want::Flag(true), basis: Basis::Vendor },
    Pin { key: "experimental_attention_variant", want: Want::Text("dsv4_hybrid"), basis: Basis::Unread },
    Pin { key: "hybrid_mla_attention", want: Want::Text("mqa_dsa"), basis: Basis::Unread },
    Pin { key: "csa_dense_mode", want: Want::Flag(true), basis: Basis::Unread },
    Pin { key: "use_attn_merger", want: Want::Flag(true), basis: Basis::Unread },
    Pin { key: "mqa_split_kv_b_proj", want: Want::Flag(true), basis: Basis::Unread },
    Pin { key: "use_qk_norm", want: Want::Flag(true), basis: Basis::Unread },
    Pin { key: "qk_norm_type", want: Want::Text("per_head"), basis: Basis::Unread },
    Pin { key: "rope_interleave", want: Want::Flag(true), basis: Basis::Unread },
    Pin { key: "hca_rope_type", want: Want::Text("yarn"), basis: Basis::Unread },
    Pin { key: "topk_method", want: Want::Text("noaux_tc"), basis: Basis::Unread },
    Pin { key: "moe_group_experts", want: Want::Flag(false), basis: Basis::Unread },
    Pin { key: "moe_layer_freq", want: Want::Int(1), basis: Basis::Unread },
    Pin { key: "mtp_shared_last_layer", want: Want::Flag(true), basis: Basis::Unread },
];


/// The field reader over the parsed object, writing refusals into `problem`
/// in upstream `config_fields.Reader`'s shape.
struct Reader<'a> {
    object: &'a Object,
    source: &'a str,
    problem: &'a mut Problem,
}

impl Reader<'_> {
    fn value(&mut self, key: &str) -> Result<Value, Error> {
        if let Some(v) = self.object.get(key) {
            return Ok(v.clone());
        }
        let text = format!("{}: {key} is missing", self.source);
        Err(refuse(self.problem, Error::BadConfig, text))
    }

    fn required_int<T: config_fields::ConfigInt>(
        &mut self,
        key: &str,
        range: config_fields::Ints,
    ) -> Result<T, Error> {
        let v = self.value(key)?;
        let text = match &v {
            Value::Number(n) => match n.as_i64() {
                Some(n) if n >= range.min && n <= range.max => match T::from_i64(n) {
                    Some(t) => return Ok(t),
                    None => Some(format!("{}: {key} is {n}, past {}", self.source, T::NAME)),
                },
                Some(n) => Some(format!(
                    "{}: {key} is {n}, outside {}..{}",
                    self.source, range.min, range.max
                )),
                None => Some(format!("{}: {key} is a number, not an integer", self.source)),
            },
            _ => Some(format!("{}: {key} is not an integer", self.source)),
        };
        Err(refuse(
            self.problem,
            Error::BadConfig,
            text.unwrap_or_default(),
        ))
    }

    fn required_float(&mut self, key: &str) -> Result<f64, Error> {
        let v = self.value(key)?;
        if let Value::Number(n) = &v {
            if let Some(i) = n.as_i64() {
                return Ok(i as f64);
            }
            if let Some(f) = n.as_f64() {
                return Ok(f);
            }
        }
        let text = format!("{}: {key} is not a number", self.source);
        Err(refuse(self.problem, Error::BadConfig, text))
    }
}

fn pinned(r: &mut Reader<'_>, pin: &Pin) -> Result<(), Error> {
    let v = r.value(pin.key).map_err(|_| Error::BadConfig)?;
    let same = match (&pin.want, &v) {
        (Want::Flag(b), Value::Bool(v)) => v == b,
        (Want::Text(s), Value::String(v)) => v == s,
        (Want::Int(n), Value::Number(v)) => v.as_i64() == Some(*n),
        _ => false,
    };
    if same {
        return Ok(());
    }
    let why = match pin.basis {
        Basis::Weights => "the weight map follows it",
        Basis::Vendor => "the vendor's plugin runs no other value",
        Basis::Unread => "its meaning is not read yet, so the engine holds the release's value",
    };
    let text = match &pin.want {
        Want::Flag(b) => format!("config.json: {} must be {}: {why}", pin.key, b),
        Want::Text(s) => format!("config.json: {} must be \"{s}\": {why}", pin.key),
        Want::Int(n) => format!("config.json: {} must be {n}: {why}", pin.key),
    };
    Err(refuse(r.problem, Error::Unsupported, text))
}

fn int(r: &mut Reader<'_>, key: &str) -> Result<u32, Error> {
    r.required_int::<u32>(
        key,
        config_fields::Ints {
            min: 1,
            max: i64::from(u32::MAX),
        },
    )
    .map_err(|_| Error::BadConfig)
}

fn positive(r: &mut Reader<'_>, key: &str) -> Result<f64, Error> {
    let x = r.required_float(key).map_err(|_| Error::BadConfig)?;
    if x <= 0.0 {
        let source = r.source;
        return Err(refuse(
            r.problem,
            Error::BadConfig,
            format!("{source}: {key} is {x}, not positive"),
        ));
    }
    Ok(x)
}

fn object(r: &mut Reader<'_>, key: &str) -> Result<Object, Error> {
    let v = r.value(key).map_err(|_| Error::BadConfig)?;
    if let Value::Object(o) = v {
        Ok(o)
    } else {
        let source = r.source;
        Err(refuse(
            r.problem,
            Error::BadConfig,
            format!("{source}: {key} is not an object"),
        ))
    }
}

/// The key's string, or `None` when it is absent or holds another kind.
fn text_of<'a>(o: &'a Object, key: &str) -> Option<&'a str> {
    o.get(key).and_then(Value::as_str)
}

fn text(r: &mut Reader<'_>, key: &str) -> Result<String, Error> {
    if r.object.get(key).is_none() {
        r.value(key).map_err(|_| Error::BadConfig)?;
    }
    let found = r.object.get(key).and_then(Value::as_str).map(str::to_owned);
    match found {
        Some(s) => Ok(s),
        None => {
            let source = r.source;
            Err(refuse(
                r.problem,
                Error::BadConfig,
                format!("{source}: {key} is not a string"),
            ))
        }
    }
}

/// Layer indices in a JSON array, each below `bound`, into `out`; the count is returned.
fn indices(r: &mut Reader<'_>, key: &str, bound: u32, out: &mut [u32]) -> Result<u32, Error> {
    let v = r.value(key).map_err(|_| Error::BadConfig)?;
    let items = match &v {
        Value::Array(a) if !a.is_empty() && a.len() <= out.len() => a,
        Value::Array(_) => {
            let n = out.len();
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!("{}: {key} must list 1 to {n} layers", r.source),
            ));
        }
        _ => {
            let n = out.len();
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!("{}: {key} must list 1 to {n} layers", r.source),
            ));
        }
    };
    for (i, e) in items.iter().enumerate() {
        let ok = matches!(e, Value::Number(n) if n.as_i64().is_some_and(|v| v >= 0 && v < i64::from(bound)));
        if !ok {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!("{}: {key} names a layer past the {bound} layers", r.source),
            ));
        }
        out[i] = e.as_u64().unwrap_or(0) as u32;
    }
    Ok(items.len() as u32)
}

fn compress_ratios(r: &mut Reader<'_>, layers: u32, out: &mut [i32; MAX_LAYERS]) -> Result<(), Error> {
    let v = r.value("compress_ratios").map_err(|_| Error::BadConfig)?;
    let items = match &v {
        Value::Array(a) if a.len() == layers as usize => a,
        _ => {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!(
                    "config.json: compress_ratios must hold one entry for each of the {layers} layers"
                ),
            ));
        }
    };
    for (i, e) in items.iter().enumerate() {
        let n = match e {
            Value::Number(n) => n.as_i64(),
            _ => None,
        };
        let Some(n) = n else {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!(
                    "config.json: compress_ratios[{i}] must be a positive ratio or -2 (a DSA layer)"
                ),
            ));
        };
        if n == 0 || (n < 0 && n != -2) || n > i64::from(i32::MAX) {
            return Err(refuse(
                r.problem,
                Error::Layout,
                format!(
                    "config.json: compress_ratios[{i}] must be a positive ratio or -2 (a DSA layer)"
                ),
            ));
        }
        out[i] = n as i32;
    }
    Ok(())
}

/// The checkpoint stores FP8 projections in 128x128 blocks and MXFP4 routed
/// experts; nothing else is read.
fn quantization(r: &mut Reader<'_>) -> Result<(), Error> {
    let q_obj = object(r, "quantization_config")?;
    let mut q = Reader {
        object: &q_obj,
        source: "config.json quantization_config",
        problem: r.problem,
    };
    let quant_method = text(&mut q, "quant_method").map_err(|_| Error::BadConfig)?;
    let fp8_fmt = text(&mut q, "fmt").map_err(|_| Error::BadConfig)?;
    let fp8 = quant_method == "fp8" && fp8_fmt == "e4m3";
    let experts = text_of(&q_obj, "expert_dtype").unwrap_or("");
    let experts = experts == "mxfp4";
    let square = match q_obj.get("weight_block_size") {
        Some(Value::Array(items)) if items.len() == 2 => items
            .iter()
            .all(|b| matches!(b, Value::Number(n) if n.as_i64() == Some(128))),
        _ => false,
    };
    if !fp8 || !experts || !square {
        return Err(refuse(
            r.problem,
            Error::Quant,
            "quantization_config: the loader reads FP8 E4M3 in 128x128 blocks with MXFP4 routed experts (the FP4 release)",
        ));
    }
    Ok(())
}

fn hca(r: &mut Reader<'_>) -> Result<Hca, Error> {
    let h = Hca {
        heads: int(r, "num_attention_heads")?,
        head_dim: int(r, "head_dim")?,
        nope: int(r, "qk_nope_head_dim")?,
        rope: int(r, "qk_rope_head_dim")?,
        q_lora: int(r, "q_lora_rank")?,
        o_groups: int(r, "o_groups")?,
        o_lora: int(r, "o_lora_rank")?,
        window: int(r, "sliding_window")?,
    };
    if int(r, "num_key_value_heads")? != 1
        || int(r, "v_head_dim")? != h.head_dim
        || u64::from(h.nope) + u64::from(h.rope) != u64::from(h.head_dim)
        || h.heads % h.o_groups != 0
    {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: HCA layers need one key/value head, values of head_dim, nope + rope = head_dim and heads that split over o_groups",
        ));
    }
    Ok(h)
}

fn mla(r: &mut Reader<'_>) -> Result<Mla, Error> {
    let m = Mla {
        heads: int(r, "hybrid_mla_num_attention_heads")?,
        q_lora: int(r, "hybrid_mla_q_lora_rank")?,
        kv_lora: int(r, "hybrid_mla_kv_lora_rank")?,
        nope: int(r, "hybrid_mla_qk_nope_head_dim")?,
        rope: int(r, "hybrid_mla_qk_rope_head_dim")?,
        value: int(r, "hybrid_mla_v_head_dim")?,
    };
    if int(r, "hybrid_mla_num_key_value_heads")? != m.heads {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: DSA layers need as many key/value heads as query heads (MLA)",
        ));
    }
    if u64::from(m.nope) + u64::from(m.rope) > u64::from(u32::MAX)
        || u64::from(m.kv_lora) + u64::from(m.rope) > u64::from(u32::MAX)
        || u64::from(m.nope) + u64::from(m.value) > u64::from(u32::MAX)
    {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: DSA projection dimensions must fit u32 for qk_nope + qk_rope, kv_lora + qk_rope and qk_nope + v_head_dim",
        ));
    }
    Ok(m)
}

fn moe(r: &mut Reader<'_>, layers: u32) -> Result<Moe, Error> {
    let m = Moe {
        experts: int(r, "n_routed_experts")?,
        topk: int(r, "num_experts_per_tok")?,
        inter: int(r, "moe_intermediate_size")?,
        latent: int(r, "moe_latent_size")?,
        dense_layers: r
            .required_int::<u32>(
                "first_k_dense_replace",
                config_fields::Ints {
                    min: 0,
                    max: i64::from(layers),
                },
            )
            .map_err(|_| Error::BadConfig)?,
        dense_inter: int(r, "intermediate_size")?,
        scale: positive(r, "routed_scaling_factor")?,
    };
    if m.experts > MAX_EXPERTS {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: n_routed_experts must not exceed 4096 for the bounded weight map",
        ));
    }
    if m.topk > m.experts || m.latent % 32 != 0 || m.inter % 32 != 0 {
        return Err(refuse(
            r.problem,
            Error::Layout,
            "config.json: experts per token within n_routed_experts, and latent and expert widths in MXFP4's groups of 32",
        ));
    }
    Ok(m)
}

fn rope(r: &mut Reader<'_>) -> Result<Rope, Error> {
    let y_obj = object(r, "rope_scaling")?;
    let mut y = Reader {
        object: &y_obj,
        source: "config.json rope_scaling",
        problem: r.problem,
    };
    let ty = text(&mut y, "type").map_err(|_| Error::BadConfig)?;
    if ty != "yarn" {
        return Err(refuse(
            r.problem,
            Error::Unsupported,
            "config.json rope_scaling: type must be \"yarn\" (the HCA layers' scaling)",
        ));
    }
    let factor = positive(&mut y, "factor")?;
    let original = int(&mut y, "original_max_position_embeddings")?;
    let beta_fast = positive(&mut y, "beta_fast")?;
    let beta_slow = positive(&mut y, "beta_slow")?;
    Ok(Rope {
        theta: positive(r, "rope_theta")?,
        compress_theta: positive(r, "compress_rope_theta")?,
        factor,
        original,
        beta_fast,
        beta_slow,
    })
}

fn dspark(r: &mut Reader<'_>, layers: u32, vocab: u32) -> Result<Dspark, Error> {
    let mut d = Dspark {
        block: int(r, "dspark_block_size")?,
        rank: int(r, "dspark_markov_rank")?,
        noise_token: int(r, "dspark_noise_token_id")?,
        taps: [0; MAX_TAPS],
        taps_n: 0,
    };
    d.taps_n = indices(r, "dspark_target_layer_ids", layers, &mut d.taps)?;
    if d.noise_token >= vocab {
        return Err(refuse(
            r.problem,
            Error::Layout,
            format!("config.json: dspark_noise_token_id is not a token of the {vocab}-token vocabulary"),
        ));
    }
    Ok(d)
}

/// config.json as the release ships it; a refusal names its key in `p`.
///
/// Upstream: `config.zig:267  pub fn parse`.
///
/// # Errors
/// [`Error::BadConfig`] when the text is not a JSON object or a required field
/// is malformed; [`Error::NotErnie55`], [`Error::Unsupported`], [`Error::Layout`],
/// [`Error::Quant`] for the corresponding refusals.
pub fn parse(json: &str, p: &mut Problem) -> Result<Config, Error> {
    let parsed: Value =
        serde_json::from_str(json).map_err(|_| refuse(p, Error::BadConfig, "config.json is not JSON"))?;
    let Value::Object(root) = parsed else {
        return Err(refuse(p, Error::BadConfig, "config.json is not an object"));
    };
    let mut r = Reader {
        object: &root,
        source: "config.json",
        problem: p,
    };
    let named = match root.get("architectures") {
        Some(Value::Array(items)) if items.len() == 1 => {
            items[0].as_str() == Some("Ernie5_5_MoeForCausalLM")
        }
        _ => false,
    };
    if !named || text_of(&root, "model_type") != Some("ernie5_5_moe") {
        return Err(refuse(
            r.problem,
            Error::NotErnie55,
            "not an ERNIE 5.5 checkpoint: architectures Ernie5_5_MoeForCausalLM, model_type ernie5_5_moe",
        ));
    }
    for pin in &PINS {
        pinned(&mut r, pin)?;
    }
    quantization(&mut r)?;
    let hidden = int(&mut r, "hidden_size")?;
    let layers = int(&mut r, "num_hidden_layers")?;
    if layers > MAX_LAYERS as u32 {
        return Err(refuse(
            r.problem,
            Error::Layout,
            format!("config.json: {layers} layers, the plan tables hold {MAX_LAYERS}"),
        ));
    }
    let vocab = int(&mut r, "vocab_size")?;
    let max_context = int(&mut r, "max_position_embeddings")?;
    let eps = positive(&mut r, "rms_norm_eps")?;
    let mut compress = [0i32; MAX_LAYERS];
    compress_ratios(&mut r, layers, &mut compress)?;
    let hca = hca(&mut r)?;
    let mla = mla(&mut r)?;
    let index = Indexer {
        heads: int(&mut r, "index_n_heads")?,
        dim: int(&mut r, "index_head_dim")?,
        topk: int(&mut r, "index_topk")?,
    };
    let moe = moe(&mut r, layers)?;
    let hc = HyperConnections {
        streams: int(&mut r, "hc_mult")?,
        sinkhorn: int(&mut r, "hc_sinkhorn_iters")?,
        eps: positive(&mut r, "hc_eps")?,
    };
    let rope = rope(&mut r)?;
    let situ_beta = positive(&mut r, "activation_situ_beta")?;
    let situ_linear_beta = positive(&mut r, "activation_situ_linear_beta")?;
    let dspark = dspark(&mut r, layers, vocab)?;
    Ok(Config {
        hidden,
        layers,
        vocab,
        max_context,
        eps,
        compress,
        hca,
        mla,
        index,
        moe,
        hc,
        rope,
        situ_beta,
        situ_linear_beta,
        dspark,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_edit::{edited, Edit, RELEASE_JSON, SMALL};

    #[test]
    fn the_release_config_parses_to_the_published_shape() {
        // Mirrors config_test.zig:11.
        let mut p = Problem::default();
        let c = parse(RELEASE_JSON, &mut p).expect("release");
        assert_eq!(c.hidden, 4096);
        assert_eq!(c.layers, 43);
        assert_eq!(c.vocab, 201216);
        assert_eq!(c.max_context, 1_048_576);
        let dsa: Vec<u32> = (0..c.layers).filter(|&i| c.is_dsa(i)).collect();
        assert_eq!(dsa, vec![7, 14, 21, 28, 35, 42]);
        assert_eq!(c.compress[0], 128);
        assert_eq!(
            c.hca,
            Hca {
                heads: 64,
                head_dim: 512,
                nope: 448,
                rope: 64,
                q_lora: 1024,
                o_groups: 8,
                o_lora: 1024,
                window: 128
            }
        );
        assert_eq!(
            c.mla,
            Mla {
                heads: 64,
                q_lora: 1024,
                kv_lora: 512,
                nope: 192,
                rope: 64,
                value: 256
            }
        );
        assert_eq!(
            c.index,
            Indexer {
                heads: 64,
                dim: 128,
                topk: 2048
            }
        );
        assert_eq!(c.moe.experts, 512);
        assert_eq!(c.moe.topk, 10);
        assert_eq!(c.moe.latent, 2048);
        assert_eq!(c.moe.dense_layers, 1);
        assert_eq!(c.moe.dense_inter, 14336);
        assert!(c.is_dense(0) && !c.is_dense(1));
        assert_eq!(
            c.hc,
            HyperConnections {
                streams: 4,
                sinkhorn: 20,
                eps: 1e-6
            }
        );
        assert_eq!(
            c.rope,
            Rope {
                theta: 8e6,
                compress_theta: 160_000.0,
                factor: 16.0,
                original: 65536,
                beta_fast: 32.0,
                beta_slow: 1.0
            }
        );
        assert_eq!(&c.dspark.taps[..c.dspark.taps_n as usize], &[40, 41, 42]);
        assert_eq!(c.dspark.block, 7);
        assert_eq!(c.dspark.rank, 256);
    }

    #[test]
    fn a_pinned_key_with_another_value_is_refused_by_name_and_so_is_a_missing_one() {
        // Mirrors config_test.zig:49.
        let cases: [(&str, Option<&str>, Error, &str); 15] = [
            ("use_vha_attention", Some("false"), Error::Unsupported, "use_vha_attention must be true: the weight map follows it"),
            ("n_shared_experts", Some("2"), Error::Unsupported, "n_shared_experts must be 1"),
            ("multimax", Some("null"), Error::Unsupported, "multimax must be \"lm_head\""),
            ("scoring_func", Some("\"softmax\""), Error::Unsupported, "scoring_func must be \"sigmoid\": the vendor's plugin runs no other value"),
            ("n_group", Some("8"), Error::Unsupported, "n_group must be 1"),
            ("csa_dense_mode", Some("false"), Error::Unsupported, "csa_dense_mode must be true: its meaning is not read yet"),
            ("use_attn_merger", None, Error::BadConfig, "config.json: use_attn_merger is missing"),
            ("compress_ratios", Some("[128, -1]"), Error::Layout, "compress_ratios must hold one entry for each of the 43 layers"),
            ("num_key_value_heads", Some("8"), Error::Layout, "HCA layers need one key/value head"),
            ("hybrid_mla_num_key_value_heads", Some("1"), Error::Layout, "DSA layers need as many key/value heads"),
            ("architectures", Some("[\"DeepseekV4ForCausalLM\"]"), Error::NotErnie55, "not an ERNIE 5.5 checkpoint"),
            ("quantization_config", Some("{\"quant_method\": \"fp8\", \"fmt\": \"e4m3\", \"weight_block_size\": [128, 128]}"), Error::Quant, "MXFP4 routed experts"),
            ("dspark_target_layer_ids", Some("[40, 43]"), Error::Layout, "names a layer past the 43 layers"),
            ("first_k_dense_replace", Some("44"), Error::BadConfig, "first_k_dense_replace is 44, outside 0..43"),
            ("rope_scaling", Some("{\"type\": \"linear\", \"factor\": 4}"), Error::Unsupported, "type must be \"yarn\""),
        ];
        for (key, value, want, says) in cases {
            let mut p = Problem::default();
            let json = edited(&[(key, value)]).expect("edited");
            assert_eq!(parse(&json, &mut p), Err(want), "{key}");
            assert!(
                p.text().contains(says),
                "{key}: got {:?}",
                p.text()
            );
        }
    }

    fn expect_layout(edits: &[Edit], part: &str) {
        let mut p = Problem::default();
        assert_eq!(parse(&edited(edits).expect("edited"), &mut p), Err(Error::Layout));
        assert!(p.text().contains(part), "got {:?}", p.text());
    }

    #[test]
    fn hca_dimension_sums_are_checked_before_layout_arithmetic() {
        // Mirrors config_test.zig:96.
        expect_layout(
            &[
                ("head_dim", Some("1")),
                ("v_head_dim", Some("1")),
                ("qk_nope_head_dim", Some("4294967295")),
                ("qk_rope_head_dim", Some("2")),
            ],
            "nope + rope = head_dim",
        );
    }

    #[test]
    fn dsa_projection_dimension_sums_cannot_exceed_their_u32_representation() {
        // Mirrors config_test.zig:108.
        for (key, value) in [
            ("hybrid_mla_qk_nope_head_dim", "4294967295"),
            ("hybrid_mla_kv_lora_rank", "4294967295"),
            ("hybrid_mla_v_head_dim", "4294967295"),
        ] {
            expect_layout(
                &[
                    (key, Some(value)),
                    ("hybrid_mla_qk_rope_head_dim", Some("2")),
                ],
                "DSA projection dimensions",
            );
        }
    }

    #[test]
    fn every_compress_ratio_entry_is_a_positive_ratio_or_minus_two_and_a_small_shape_passes() {
        // Mirrors config_test.zig:117.
        let mut p = Problem::default();
        let c = parse(&edited(SMALL).expect("edited"), &mut p).expect("small");
        assert!(!c.is_dsa(0) && c.is_dsa(1) && c.compress[2] == 4);
        assert_eq!(c.dspark.taps_n, 2);
        for bad in ["[4, 0, 4, 4]", "[4, -1, 4, 4]", "[4, -3, 4, 4]", "[4, 2.5, 4, 4]"] {
            let mut edits = SMALL.to_vec();
            edits[2] = ("compress_ratios", Some(bad));
            let mut p = Problem::default();
            assert_eq!(parse(&edited(&edits).expect("edited"), &mut p), Err(Error::Layout), "{bad}");
        }
    }

    #[test]
    fn expert_counts_stay_inside_the_bounded_weight_report_budget() {
        // Mirrors config_test.zig:131.
        expect_layout(
            &[
                ("n_routed_experts", Some("4294967295")),
                ("num_experts_per_tok", Some("1")),
            ],
            "n_routed_experts must not exceed",
        );
    }
}
