//! Day-0's admission: the config keys, values and tensors it implements,
//! none defaulted; anything else refused by name.
//!
//! Port of `zig/src/core/myelin/day0_admit.zig` (347 lines). `std.json`
//! becomes serde_json; the caller's allocator and error union become an
//! `Option` with the reason in a `String`.

use serde_json::Value as Json;

/// day0_kernels' attention keeps a head in `q_sh[256]` and `sg_out[4 * 256]`
/// at its 128-thread launch.
///
/// Upstream: `day0_admit.zig:6  pub const max_head_dim`.
pub const MAX_HEAD_DIM: u32 = 256;
/// Upstream: `day0_admit.zig:7  pub const attention_threads`.
pub const ATTENTION_THREADS: u32 = 128;

/// llama3 rope scaling, every field given; None rope_scaling is plain rope.
///
/// Upstream: `day0_admit.zig:10  pub const Llama3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3 {
    pub factor: f32,
    pub low_freq: f32,
    pub high_freq: f32,
    pub orig_max_pos: f32,
}

/// The admitted model config.
///
/// Upstream: `day0_admit.zig:12  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub max_pos: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub llama3: Option<Llama3>,
    pub tie_embeddings: bool,
    pub quant: Option<Quant>,
    pub moe: Option<Moe>,
}

/// MLX affine quantization, one width and group for every quantized tensor
/// (day0_quant_kernels' qmv and qmm).
///
/// Upstream: `day0_admit.zig:30  pub const Quant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quant {
    pub bits: u8,
    pub group: u16,
}

/// Top-K experts in every layer: softmax over all router logits, the top K,
/// renormalized when `norm_topk`.
///
/// Upstream: `day0_admit.zig:32  pub const Moe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moe {
    pub experts: u32,
    pub top_k: u32,
    pub width: u32,
    pub norm_topk: bool,
}

/// day0_moe_route keeps every router logit in `vals[256]` and its picks in
/// 16 slots.
///
/// Upstream: `day0_admit.zig:34  pub const max_experts`.
pub const MAX_EXPERTS: u32 = 256;
/// Upstream: `day0_admit.zig:35  pub const max_top_k`.
pub const MAX_TOP_K: u32 = 16;

/// A tensor's dtype as Day-0 reads it: BF16 values, or MLX's packed u32
/// codes.
///
/// Upstream: `day0_admit.zig:38  pub const Dtype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    U32,
    Other,
}

impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Dtype::Bf16 => "bf16",
            Dtype::U32 => "u32",
            Dtype::Other => "other",
        })
    }
}

/// Keys that carry no arithmetic: names, tokenizer ids and training settings.
///
/// Upstream: `day0_admit.zig:47  const inert`.
const INERT: &[&str] = &[
    "architectures",
    "model_type",
    "transformers_version",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "use_cache",
    "initializer_range",
    "_name_or_path",
    "router_aux_loss_coef",
    "output_router_logits",
    "router_jitter_noise",
];

/// Keys read below, each with the only values Day-0 implements.
///
/// Upstream: `day0_admit.zig:49  const read`.
const READ: &[&str] = &[
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "hidden_act",
    "tie_word_embeddings",
    "head_dim",
    "rope_scaling",
    "torch_dtype",
    "dtype",
    "attention_dropout",
    "attention_bias",
    "mlp_bias",
    "pretraining_tp",
    "use_sliding_window",
    "sliding_window",
    "max_window_layers",
    "quantization",
    "quantization_config",
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "norm_topk_prob",
    "decoder_sparse_step",
    "mlp_only_layers",
];

fn one_of(key: &str, names: &[&str]) -> bool {
    names.contains(&key)
}

fn object(v: &Json) -> Option<&serde_json::Map<String, Json>> {
    v.as_object()
}

fn number(v: &Json) -> Option<f64> {
    match v {
        Json::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// The admitted config, or None with `why` naming the first key, value or
/// limit Day-0 does not implement.
///
/// Upstream: `day0_admit.zig:62  pub fn config`.
#[allow(clippy::too_many_lines)]
pub fn config(raw: &str, why: &mut String) -> Option<Config> {
    let Ok(parsed) = serde_json::from_str::<Json>(raw) else {
        *why = "config.json is not valid JSON".to_string();
        return None;
    };
    let Some(o) = object(&parsed) else {
        *why = "config.json is not a JSON object".to_string();
        return None;
    };
    for key in o.keys() {
        if one_of(key, INERT) || one_of(key, READ) {
            continue;
        }
        *why = format!("Day-0 does not implement config key \"{key}\"");
        return None;
    }
    let hidden = need(o, "hidden_size", why)?;
    let heads = need(o, "num_attention_heads", why)?;
    let kv_heads = need(o, "num_key_value_heads", why)?;
    let mut c = Config {
        hidden,
        intermediate: need(o, "intermediate_size", why)?,
        layers: need(o, "num_hidden_layers", why)?,
        heads,
        kv_heads,
        head_dim: 0,
        vocab: need(o, "vocab_size", why)?,
        max_pos: need(o, "max_position_embeddings", why)?,
        eps: need_f(o, "rms_norm_eps", why)?,
        rope_theta: need_f(o, "rope_theta", why)?,
        llama3: None,
        tie_embeddings: false,
        quant: None,
        moe: None,
    };
    // head_dim alone may be absent: it is then hidden_size /
    // num_attention_heads, as the architecture defines it.
    c.head_dim = match o.get("head_dim") {
        Some(_) => need(o, "head_dim", why)?,
        None => {
            if hidden % heads == 0 {
                hidden / heads
            } else {
                *why =
                    "head_dim is absent and hidden_size is not a multiple of num_attention_heads"
                        .to_string();
                return None;
            }
        }
    };
    if c.head_dim > MAX_HEAD_DIM || c.head_dim % 2 != 0 || c.hidden < 64 || heads % kv_heads != 0 {
        *why = format!(
            "Day-0 serves an even head_dim up to {MAX_HEAD_DIM}, hidden_size from 64 and whole query groups (head_dim {}, {heads} heads, {kv_heads} key/value heads)",
            c.head_dim
        );
        return None;
    }
    let Some(act) = o.get("hidden_act") else {
        missing(why, "hidden_act");
        return None;
    };
    if act.as_str() != Some("silu") {
        refuse(why, "hidden_act", "\"silu\"");
        return None;
    }
    let Some(tie) = o.get("tie_word_embeddings") else {
        missing(why, "tie_word_embeddings");
        return None;
    };
    let Some(tie) = tie.as_bool() else {
        refuse(why, "tie_word_embeddings", "true or false");
        return None;
    };
    c.tie_embeddings = tie;
    for key in ["torch_dtype", "dtype"] {
        if let Some(v) = o.get(key) {
            if v.as_str() != Some("bfloat16") {
                refuse(why, key, "\"bfloat16\"");
                return None;
            }
        }
    }
    for key in ["attention_bias", "mlp_bias", "use_sliding_window"] {
        if let Some(v) = o.get(key) {
            if v.as_bool() != Some(false) {
                refuse(why, key, "false");
                return None;
            }
        }
    }
    if let Some(v) = o.get("attention_dropout") {
        if number(v) != Some(0.0) {
            refuse(why, "attention_dropout", "0");
            return None;
        }
    }
    if let Some(v) = o.get("pretraining_tp") {
        if number(v) != Some(1.0) {
            refuse(why, "pretraining_tp", "1");
            return None;
        }
    }
    // A window or its layer count is inert only when the config says no
    // sliding window is used.
    let unused_window = o.get("use_sliding_window").and_then(Json::as_bool) == Some(false);
    if let Some(v) = o.get("sliding_window") {
        if !v.is_null() && !unused_window {
            refuse(
                why,
                "sliding_window",
                "null, or any with use_sliding_window false",
            );
            return None;
        }
    }
    if o.get("max_window_layers").is_some() && !unused_window {
        refuse(
            why,
            "max_window_layers",
            "absent, or any with use_sliding_window false",
        );
        return None;
    }
    if let Some(rs) = o.get("rope_scaling") {
        if !rs.is_null() {
            c.llama3 = Some(llama3(rs, why)?);
        }
    }
    for key in ["quantization", "quantization_config"] {
        if let Some(q) = o.get(key) {
            let got = quant(key, q, why)?;
            if let Some(had) = c.quant {
                if had.bits != got.bits || had.group != got.group {
                    refuse(why, key, "equal to quantization");
                    return None;
                }
            }
            c.quant = Some(got);
        }
    }
    match moe(o, c.intermediate, why) {
        Some(m) => c.moe = Some(m),
        None => {
            if !why.is_empty() {
                return None;
            }
        }
    }
    Some(c)
}

/// MLX's affine block: bits 4 or 8, group_size 32, 64 or 128, mode affine;
/// per-module overrides are refused.
///
/// Upstream: `day0_admit.zig:133  fn quant`.
fn quant(key: &str, q: &Json, why: &mut String) -> Option<Quant> {
    let Some(obj) = q.as_object() else {
        refuse(why, key, "an MLX affine object");
        return None;
    };
    for field in obj.keys() {
        if !one_of(field, &["bits", "group_size", "mode"]) {
            *why = format!(
                "Day-0 does not implement {key} key \"{field}\" (one width and group for every tensor)"
            );
            return None;
        }
    }
    if let Some(m) = obj.get("mode") {
        if m.as_str() != Some("affine") {
            refuse(why, "quantization mode", "\"affine\"");
            return None;
        }
    }
    let Some(bits) = need(obj, "bits", why) else {
        named(why, key);
        return None;
    };
    let Some(group) = need(obj, "group_size", why) else {
        named(why, key);
        return None;
    };
    if bits != 4 && bits != 8 {
        refuse(why, "quantization bits", "4 or 8");
        return None;
    }
    if group != 32 && group != 64 && group != 128 {
        refuse(why, "quantization group_size", "32, 64 or 128");
        return None;
    }
    Some(Quant {
        bits: bits as u8,
        group: group as u16,
    })
}

/// Experts in every layer: Qwen's num_experts with norm_topk_prob given, or
/// Mixtral's num_local_experts (renormalized).
///
/// Upstream: `day0_admit.zig:148  fn moe`.
fn moe(o: &serde_json::Map<String, Json>, intermediate: u32, why: &mut String) -> Option<Moe> {
    why.clear();
    let qwen = o.get("num_experts").is_some();
    let mixtral = o.get("num_local_experts").is_some();
    if !qwen && !mixtral {
        for key in [
            "num_experts_per_tok",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ] {
            if o.get(key).is_some() {
                refuse(why, key, "with num_experts or num_local_experts");
                return None;
            }
        }
        return None;
    }
    if qwen && mixtral {
        refuse(why, "num_local_experts", "absent with num_experts");
        return None;
    }
    let experts = need(
        o,
        if qwen {
            "num_experts"
        } else {
            "num_local_experts"
        },
        why,
    )?;
    let top_k = need(o, "num_experts_per_tok", why)?;
    if !(2..=MAX_EXPERTS).contains(&experts) || top_k > MAX_TOP_K || top_k > experts {
        *why = format!(
            "Day-0 routes 2 to {MAX_EXPERTS} experts, the top 1 to {MAX_TOP_K} (this config: {experts} experts, top {top_k})"
        );
        return None;
    }
    // Mixtral's softmax over the picked logits is the full softmax
    // renormalized.
    let mut norm_topk = true;
    if qwen {
        let Some(v) = o.get("norm_topk_prob") else {
            missing(why, "norm_topk_prob");
            return None;
        };
        let Some(v) = v.as_bool() else {
            refuse(why, "norm_topk_prob", "true or false");
            return None;
        };
        norm_topk = v;
    } else if o.get("norm_topk_prob").is_some() {
        refuse(why, "norm_topk_prob", "absent with num_local_experts");
        return None;
    }
    if let Some(v) = o.get("decoder_sparse_step") {
        if number(v) != Some(1.0) {
            refuse(why, "decoder_sparse_step", "1 (experts in every layer)");
            return None;
        }
    }
    if let Some(v) = o.get("mlp_only_layers") {
        if v.as_array().is_none_or(|a| !a.is_empty()) {
            refuse(why, "mlp_only_layers", "[] (experts in every layer)");
            return None;
        }
    }
    let width = if o.get("moe_intermediate_size").is_some() {
        need(o, "moe_intermediate_size", why)?
    } else {
        intermediate
    };
    Some(Moe {
        experts,
        top_k,
        width,
        norm_topk,
    })
}

/// Upstream: `day0_admit.zig:177  fn llama3`.
fn llama3(rs: &Json, why: &mut String) -> Option<Llama3> {
    let Some(obj) = rs.as_object() else {
        refuse(why, "rope_scaling", "null or a llama3 object");
        return None;
    };
    let keys = [
        "rope_type",
        "type",
        "factor",
        "low_freq_factor",
        "high_freq_factor",
        "original_max_position_embeddings",
    ];
    for field in obj.keys() {
        if !one_of(field, &keys) {
            *why = format!("Day-0 does not implement rope_scaling key \"{field}\"");
            return None;
        }
    }
    let Some(kind) = obj.get("rope_type").or_else(|| obj.get("type")) else {
        missing(why, "rope_scaling.rope_type");
        return None;
    };
    if kind.as_str() != Some("llama3") {
        *why = format!(
            "Day-0 implements plain and llama3 rope only, not rope_scaling type {}",
            kind.as_str().unwrap_or("(not a string)")
        );
        return None;
    }
    Some(Llama3 {
        factor: need_f(obj, "factor", why)?,
        low_freq: need_f(obj, "low_freq_factor", why)?,
        high_freq: need_f(obj, "high_freq_factor", why)?,
        orig_max_pos: need_f(obj, "original_max_position_embeddings", why)?,
    })
}

/// A tensor's dims as safetensors lists them (HF linear weights are
/// `[out, in]`; stacked experts lead with E).
///
/// Upstream: `day0_admit.zig:199  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    dims: [usize; 3],
    rank: u8,
}

impl Shape {
    fn of(d: &[usize]) -> Shape {
        assert!(d.len() <= 3, "a shape has at most three dims: {d:?}");
        let mut out = Shape {
            dims: [0; 3],
            rank: d.len() as u8,
        };
        out.dims[..d.len()].copy_from_slice(d);
        out
    }

    /// The dims that are set.
    ///
    /// Upstream: `day0_admit.zig:207  pub fn slice`.
    pub fn slice(&self) -> &[usize] {
        &self.dims[..self.rank as usize]
    }
}

/// Part `part` of a linear `[out, in]` (times `stack` experts when
/// `stack > 0`): BF16 weight, or MLX's codes and groups.
///
/// Upstream: `day0_admit.zig:213  fn linear`.
fn linear(c: &Config, out: usize, in_: usize, stack: usize, part: &str, d: Dtype) -> Option<Shape> {
    let lead: &[usize] = if stack > 0 { &[stack] } else { &[] };
    let mut dims = [0usize; 3];
    dims[..lead.len()].copy_from_slice(lead);
    let rest = &mut dims[lead.len()..][..2];
    if part == "weight" && d == Dtype::Bf16 {
        rest.copy_from_slice(&[out, in_]);
    } else {
        let q = c.quant?;
        if part == "weight" && d == Dtype::U32 && in_ * q.bits as usize % 32 == 0 {
            rest.copy_from_slice(&[out, in_ * q.bits as usize / 32]);
        } else if (part == "scales" || part == "biases")
            && d == Dtype::Bf16
            && in_ % q.group as usize == 0
        {
            rest.copy_from_slice(&[out, in_ / q.group as usize]);
        } else {
            return None;
        }
    }
    Some(Shape::of(&dims[..lead.len() + 2]))
}

/// The rest after `prefix`, if `name` starts with it.
///
/// Upstream: `day0_admit.zig:220  fn eat`.
fn eat<'n>(name: &'n str, prefix: &str) -> Option<&'n str> {
    name.strip_prefix(prefix)
}

/// `"N.<rest>"` with N a canonical index below `limit`: N and the rest.
///
/// Upstream: `day0_admit.zig:223  fn index`.
fn index(name: &str, limit: usize) -> Option<(usize, &str)> {
    let dot = name.find('.')?;
    if dot == 0 || (dot > 1 && name.starts_with('0')) {
        return None;
    }
    let i: usize = name[..dot].parse().ok()?;
    if i < limit {
        Some((i, &name[dot + 1..]))
    } else {
        None
    }
}

/// `"<base>.<part>"`: the base and its part (weight, scales or biases).
///
/// Upstream: `day0_admit.zig:230  fn split`.
fn split(name: &str) -> Option<(&str, &str)> {
    let dot = name.rfind('.')?;
    Some((&name[..dot], &name[dot + 1..]))
}

/// The shape Day-0 reads `name` with as dtype `d` under `c`; None for a
/// tensor or dtype it does not implement.
///
/// Upstream: `day0_admit.zig:235  pub fn expected`.
#[allow(clippy::too_many_lines)]
pub fn expected(c: &Config, name: &str, d: Dtype) -> Option<Shape> {
    let h = c.hidden as usize;
    let q = c.heads as usize * c.head_dim as usize;
    let kv = c.kv_heads as usize * c.head_dim as usize;
    let ff = c.intermediate as usize;
    // Norms and biases are BF16 vectors.
    let vec = d == Dtype::Bf16;
    if name == "model.norm.weight" {
        return if vec { Some(Shape::of(&[h])) } else { None };
    }
    let (top, part) = split(name)?;
    if top == "model.embed_tokens" {
        return linear(c, c.vocab as usize, h, 0, part, d);
    }
    if top == "lm_head" {
        return if c.tie_embeddings {
            None
        } else {
            linear(c, c.vocab as usize, h, 0, part, d)
        };
    }
    let (_, rest) = index(eat(name, "model.layers.")?, c.layers as usize)?;
    let vectors = [
        ("input_layernorm.weight", h),
        ("post_attention_layernorm.weight", h),
        ("self_attn.q_proj.bias", q),
        ("self_attn.k_proj.bias", kv),
        ("self_attn.v_proj.bias", kv),
        ("self_attn.q_norm.weight", c.head_dim as usize),
        ("self_attn.k_norm.weight", c.head_dim as usize),
    ];
    for (tensor, dim) in vectors {
        if rest == tensor {
            return if vec { Some(Shape::of(&[dim])) } else { None };
        }
    }
    let (base, part) = split(rest)?;
    let attn = [
        ("self_attn.q_proj", q, h),
        ("self_attn.k_proj", kv, h),
        ("self_attn.v_proj", kv, h),
        ("self_attn.o_proj", h, q),
    ];
    for (tensor, out, in_) in attn {
        if base == tensor {
            return linear(c, out, in_, 0, part, d);
        }
    }
    let Some(m) = c.moe else {
        let mlp = [
            ("mlp.gate_proj", ff, h),
            ("mlp.up_proj", ff, h),
            ("mlp.down_proj", h, ff),
        ];
        for (tensor, out, in_) in mlp {
            if base == tensor {
                return linear(c, out, in_, 0, part, d);
            }
        }
        return None;
    };
    let e = m.experts as usize;
    let w = m.width as usize;
    if base == "mlp.gate" || base == "block_sparse_moe.gate" {
        return linear(c, e, h, 0, part, d);
    }
    let stacked = [
        ("mlp.switch_mlp.gate_proj", w, h),
        ("mlp.switch_mlp.up_proj", w, h),
        ("mlp.switch_mlp.down_proj", h, w),
    ];
    for (tensor, out, in_) in stacked {
        if base == tensor {
            return linear(c, out, in_, e, part, d);
        }
    }
    let banks = [
        ("mlp.experts.", ["gate_proj", "up_proj", "down_proj"]),
        ("block_sparse_moe.experts.", ["w1", "w3", "w2"]),
    ];
    for (prefix, names) in banks {
        if let Some(tail) = eat(base, prefix) {
            let (_, tail) = index(tail, e)?;
            for (name, (out, in_)) in names.into_iter().zip([(w, h), (w, h), (h, w)]) {
                if tail == name {
                    return linear(c, out, in_, 0, part, d);
                }
            }
        }
    }
    None
}

/// None when `name` is a tensor Day-0 reads with its config's dtype and
/// shape; else why it is refused.
///
/// Upstream: `day0_admit.zig:291  pub fn tensor`.
pub fn tensor(c: &Config, name: &str, d: Dtype, shape: &[usize]) -> Option<String> {
    let Some(want) = expected(c, name, d) else {
        if expected(c, name, Dtype::Bf16).is_some() || expected(c, name, Dtype::U32).is_some() {
            return Some(format!(
                "Day-0 does not read {name} as {d} under this config"
            ));
        }
        return Some(format!("Day-0 does not implement tensor {name}"));
    };
    if want.slice() != shape {
        return Some(format!(
            "{name} has shape {shape:?}; this config needs {:?}",
            want.slice()
        ));
    }
    None
}

/// A layer's q, k and v biases come all together or not at all.
///
/// Upstream: `day0_admit.zig:302  pub fn biases`.
pub fn biases(q: bool, k: bool, v: bool) -> bool {
    q == k && k == v
}

fn missing(why: &mut String, key: &str) {
    *why = format!("config.json has no {key}, and Day-0 assumes no default");
}

fn refuse(why: &mut String, key: &str, want: &str) {
    *why = format!("Day-0 implements {key} {want} only");
}

/// A refusal from inside block `key`, naming the block.
fn named(why: &mut String, key: &str) {
    *why = format!("{key}: {why}");
}

/// A positive integer.
fn need(o: &serde_json::Map<String, Json>, key: &str, why: &mut String) -> Option<u32> {
    let Some(v) = o.get(key) else {
        missing(why, key);
        return None;
    };
    match v.as_u64() {
        Some(n) if n > 0 && n <= u64::from(u32::MAX) => Some(n as u32),
        _ => {
            refuse(why, key, "a positive integer");
            None
        }
    }
}

/// A positive finite number.
fn need_f(o: &serde_json::Map<String, Json>, key: &str, why: &mut String) -> Option<f32> {
    let Some(v) = o.get(key) else {
        missing(why, key);
        return None;
    };
    let Some(f) = number(v) else {
        refuse(why, key, "a number");
        return None;
    };
    if !f.is_finite() || f <= 0.0 {
        refuse(why, key, "a positive number");
        return None;
    }
    Some(f as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain GQA SiLU config the upstream walks start from.
    ///
    /// Upstream: `day0_admit_test.zig:7  const mistral` (its multiline literal
    /// copied by generator).
    const MISTRAL: &str = r#"{"architectures": ["MistralForCausalLM"], "model_type": "mistral", "hidden_size": 4096, "intermediate_size": 14336,
 "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32768,
 "max_position_embeddings": 32768, "rms_norm_eps": 1e-05, "rope_theta": 1000000.0, "hidden_act": "silu",
 "tie_word_embeddings": false, "sliding_window": null, "torch_dtype": "bfloat16", "attention_dropout": 0.0,
 "bos_token_id": 1, "eos_token_id": 2, "use_cache": true, "initializer_range": 0.02, "transformers_version": "4.42.0"}
"#;

    /// The MLX affine 4-bit Qwen3 MoE config.
    ///
    /// Upstream: `day0_admit_test.zig:144  const qwen3_moe_4bit` (copied by
    /// generator).
    const QWEN3_MOE_4BIT: &str = r#"{"model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 48,
 "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936,
 "max_position_embeddings": 40960, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "hidden_act": "silu",
 "tie_word_embeddings": false, "attention_bias": false, "num_experts": 128, "num_experts_per_tok": 8,
 "moe_intermediate_size": 768, "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [],
 "router_aux_loss_coef": 0.001, "output_router_logits": false, "use_sliding_window": false, "sliding_window": null,
 "max_window_layers": 48, "quantization": {"group_size": 64, "bits": 4}, "quantization_config": {"group_size": 64, "bits": 4}}
"#;

    fn refusal(raw: &str) -> String {
        let mut why = String::new();
        match config(raw, &mut why) {
            Some(_) => panic!("admitted"),
            None => why,
        }
    }

    fn expect_refused(raw: &str, part: &str) {
        let why = refusal(raw);
        assert!(why.contains(part), "refusal {why:?} does not name {part:?}");
    }

    /// Upstream: `day0_admit_test.zig:41  test "Day-0 admits a plain GQA SiLU
    /// config with exactly its own values"`.
    #[test]
    fn admits_a_plain_gqa_silu_config_with_exactly_its_own_values() {
        let mut why = String::new();
        let c = config(MISTRAL, &mut why).unwrap_or_else(|| panic!("refused: {why}"));
        assert_eq!(
            c,
            Config {
                hidden: 4096,
                intermediate: 14336,
                layers: 32,
                heads: 32,
                kv_heads: 8,
                head_dim: 128,
                vocab: 32768,
                max_pos: 32768,
                eps: 1e-05,
                rope_theta: 1000000.0,
                llama3: None,
                tie_embeddings: false,
                quant: None,
                moe: None,
            }
        );
    }

    /// Upstream: `day0_admit_test.zig:50  test "Day-0 refuses Gemma 2, Gemma
    /// 3, Granite and a yarn Llama by the key it lacks"` and `:62  test
    /// "Day-0 refuses what its kernels do not do: GELU, a live window, biases,
    /// wide heads"`, folded into mutations of the plain config.
    #[test]
    fn refuses_what_its_kernels_do_not_do_by_name() {
        let swaps: &[(&str, &str, &str)] = &[
            (
                "\"hidden_act\": \"silu\"",
                "\"hidden_act\": \"gelu\"",
                "hidden_act",
            ),
            (
                "\"sliding_window\": null",
                "\"sliding_window\": 4096",
                "sliding_window",
            ),
            (
                "\"attention_dropout\": 0.0",
                "\"attention_bias\": true",
                "attention_bias",
            ),
            (
                "\"attention_dropout\": 0.0",
                "\"mlp_bias\": true",
                "mlp_bias",
            ),
            (
                "\"attention_dropout\": 0.0",
                "\"pretraining_tp\": 2",
                "pretraining_tp",
            ),
            (
                "\"torch_dtype\": \"bfloat16\"",
                "\"torch_dtype\": \"float16\"",
                "torch_dtype",
            ),
            (
                "\"num_attention_heads\": 32",
                "\"num_attention_heads\": 8",
                "head_dim up to 256",
            ),
            (
                "\"sliding_window\": null",
                "\"sliding_window\": null, \"quantization_config\": {}",
                "quantization_config",
            ),
        ];
        for (from, to, part) in swaps {
            let raw = MISTRAL.replace(from, to);
            assert_ne!(raw, MISTRAL);
            expect_refused(&raw, part);
        }
        // Qwen2's inert window: a size with use_sliding_window false is
        // admitted.
        let qwen = MISTRAL.replace(
            "\"sliding_window\": null",
            "\"sliding_window\": 131072, \"use_sliding_window\": false, \"max_window_layers\": 28",
        );
        let mut why = String::new();
        assert!(config(&qwen, &mut why).is_some(), "refused: {why}");
        // A llama3 rope with a field missing names it.
        let yarn = MISTRAL.replace(
            "\"sliding_window\": null",
            "\"sliding_window\": null, \"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 8.0, \"high_freq_factor\": 4.0, \"original_max_position_embeddings\": 8192}",
        );
        expect_refused(&yarn, "low_freq_factor");
        let yarn = MISTRAL.replace(
            "\"sliding_window\": null",
            "\"sliding_window\": null, \"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 4.0, \"original_max_position_embeddings\": 32768}",
        );
        expect_refused(&yarn, "rope_scaling type yarn");
    }

    /// Upstream: `day0_admit_test.zig:78  test "Day-0 assumes no default:
    /// every value it uses must be in config.json"`.
    #[test]
    fn assumes_no_default() {
        for key in [
            "num_key_value_heads",
            "rms_norm_eps",
            "rope_theta",
            "max_position_embeddings",
            "hidden_act",
            "tie_word_embeddings",
            "vocab_size",
        ] {
            let mut parsed: serde_json::Map<String, Json> = serde_json::from_str::<Json>(MISTRAL)
                .unwrap()
                .as_object()
                .unwrap()
                .clone();
            parsed.remove(key);
            let text = serde_json::to_string(&Json::Object(parsed)).unwrap();
            expect_refused(&text, key);
        }
    }

    /// Upstream: `day0_admit_test.zig:106  test "Day-0 reads only its own
    /// tensors, at the config's dtypes and shapes"`.
    #[test]
    fn reads_only_its_own_tensors() {
        let c = Config {
            hidden: 64,
            intermediate: 192,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            vocab: 100,
            max_pos: 128,
            eps: 1e-5,
            rope_theta: 1e4,
            llama3: None,
            tie_embeddings: true,
            quant: None,
            moe: None,
        };
        assert_eq!(
            tensor(&c, "model.embed_tokens.weight", Dtype::Bf16, &[100, 64]),
            None
        );
        assert_eq!(
            tensor(
                &c,
                "model.layers.1.self_attn.k_proj.weight",
                Dtype::Bf16,
                &[32, 64]
            ),
            None
        );
        assert_eq!(
            tensor(
                &c,
                "model.layers.0.mlp.down_proj.weight",
                Dtype::Bf16,
                &[64, 192]
            ),
            None
        );
        // Qwen3's q norm.
        assert_eq!(
            tensor(
                &c,
                "model.layers.0.self_attn.q_norm.weight",
                Dtype::Bf16,
                &[16]
            ),
            None
        );
        let refused: &[(&str, Dtype, &[usize])] = &[
            ("model.layers.0.self_attn.q_norm.weight", Dtype::Bf16, &[64]),
            (
                "model.layers.0.pre_feedforward_layernorm.weight",
                Dtype::Bf16,
                &[64],
            ),
            ("model.layers.2.mlp.up_proj.weight", Dtype::Bf16, &[192, 64]),
            (
                "model.layers.01.mlp.up_proj.weight",
                Dtype::Bf16,
                &[192, 64],
            ),
            ("lm_head.weight", Dtype::Bf16, &[100, 64]),
            (
                "model.layers.0.self_attn.k_proj.weight",
                Dtype::Bf16,
                &[64, 64],
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                Dtype::Other,
                &[32, 64],
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                Dtype::U32,
                &[32, 8],
            ),
            (
                "model.layers.0.self_attn.k_proj.scales",
                Dtype::Bf16,
                &[32, 1],
            ),
            ("model.layers.0.mlp.gate.weight", Dtype::Bf16, &[8, 64]),
            (
                "model.layers.0.self_attn.rotary_emb.inv_freq",
                Dtype::Other,
                &[8],
            ),
        ];
        for (name, d, shape) in refused {
            assert!(tensor(&c, name, *d, shape).is_some(), "{name}");
        }
        assert!(
            biases(true, true, true) && biases(false, false, false) && !biases(true, false, true)
        );
    }

    /// Upstream: `day0_admit_test.zig:160  test "Day-0 admits MLX affine
    /// 4/8-bit and Top-K experts, each value given"`.
    #[test]
    fn admits_affine_quantization_and_top_k_experts() {
        let mut why = String::new();
        let c = config(QWEN3_MOE_4BIT, &mut why).unwrap_or_else(|| panic!("refused: {why}"));
        assert_eq!(c.quant, Some(Quant { bits: 4, group: 64 }));
        assert_eq!(
            c.moe,
            Some(Moe {
                experts: 128,
                top_k: 8,
                width: 768,
                norm_topk: true,
            })
        );
        let mixtral = MISTRAL.replace(
            "\"sliding_window\": null",
            "\"sliding_window\": null, \"num_local_experts\": 8, \"num_experts_per_tok\": 2",
        );
        let m = config(&mixtral, &mut why).unwrap_or_else(|| panic!("refused: {why}"));
        assert_eq!(
            m.moe,
            Some(Moe {
                experts: 8,
                top_k: 2,
                width: 14336,
                norm_topk: true,
            })
        );
    }

    /// Upstream: `day0_admit_test.zig:177  test "Day-0 refuses quantization
    /// and experts its kernels do not do, by name"`.
    #[test]
    fn refuses_quantization_and_experts_by_name() {
        let cases: &[(&str, &str, &str)] = &[
            (
                "\"quantization\": {\"group_size\": 64, \"bits\": 4}",
                "\"quantization\": {\"group_size\": 64, \"bits\": 4, \"model.layers.0.mlp.gate\": {\"group_size\": 64, \"bits\": 8}}",
                "model.layers.0.mlp.gate",
            ),
            (
                "\"quantization\": {\"group_size\": 64, \"bits\": 4}",
                "\"quantization\": {\"group_size\": 64, \"bits\": 3}",
                "4 or 8",
            ),
            (
                "\"quantization\": {\"group_size\": 64, \"bits\": 4}",
                "\"quantization\": {\"group_size\": 16, \"bits\": 4}",
                "32, 64 or 128",
            ),
            (
                "\"quantization\": {\"group_size\": 64, \"bits\": 4}",
                "\"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"mxfp4\"}",
                "affine",
            ),
            (
                "\"quantization_config\": {\"group_size\": 64, \"bits\": 4}",
                "\"quantization_config\": {\"group_size\": 32, \"bits\": 4}",
                "equal to quantization",
            ),
            ("\"norm_topk_prob\": true, ", "", "norm_topk_prob"),
            (
                "\"num_experts\": 128",
                "\"num_experts\": 512",
                "256 experts",
            ),
            (
                "\"num_experts_per_tok\": 8",
                "\"num_experts_per_tok\": 32",
                "top 1 to 16",
            ),
            (
                "\"mlp_only_layers\": []",
                "\"mlp_only_layers\": [0]",
                "mlp_only_layers",
            ),
            (
                "\"decoder_sparse_step\": 1",
                "\"decoder_sparse_step\": 2",
                "decoder_sparse_step",
            ),
            (
                "\"router_aux_loss_coef\": 0.001",
                "\"shared_expert_intermediate_size\": 5632",
                "shared_expert_intermediate_size",
            ),
        ];
        for (from, to, part) in cases {
            let raw = QWEN3_MOE_4BIT.replace(from, to);
            assert_ne!(raw, QWEN3_MOE_4BIT, "{from}");
            expect_refused(&raw, part);
        }
        let dense_moe_key = MISTRAL.replace(
            "\"sliding_window\": null",
            "\"sliding_window\": null, \"num_experts_per_tok\": 2",
        );
        expect_refused(&dense_moe_key, "num_experts_per_tok");
    }

    /// Upstream: `day0_admit_test.zig:200  test "Day-0 reads MLX codes,
    /// scales and biases and expert banks at the config's shapes only"`.
    #[test]
    fn reads_mlx_codes_scales_and_expert_banks() {
        let mut why = String::new();
        let c = config(QWEN3_MOE_4BIT, &mut why).unwrap_or_else(|| panic!("refused: {why}"));
        let ok: &[(&str, Dtype, &[usize])] = &[
            ("model.embed_tokens.weight", Dtype::U32, &[151936, 256]),
            ("model.embed_tokens.scales", Dtype::Bf16, &[151936, 32]),
            ("lm_head.biases", Dtype::Bf16, &[151936, 32]),
            (
                "model.layers.47.self_attn.o_proj.weight",
                Dtype::U32,
                &[2048, 512],
            ),
            (
                "model.layers.0.self_attn.k_norm.weight",
                Dtype::Bf16,
                &[128],
            ),
            ("model.layers.0.mlp.gate.weight", Dtype::U32, &[128, 256]),
            (
                "model.layers.0.mlp.experts.127.down_proj.weight",
                Dtype::U32,
                &[2048, 96],
            ),
            (
                "model.layers.0.mlp.experts.0.gate_proj.scales",
                Dtype::Bf16,
                &[768, 32],
            ),
            (
                "model.layers.3.mlp.switch_mlp.up_proj.weight",
                Dtype::U32,
                &[128, 768, 256],
            ),
            (
                "model.layers.3.mlp.switch_mlp.down_proj.biases",
                Dtype::Bf16,
                &[128, 2048, 12],
            ),
            // A layer MLX left in BF16.
            (
                "model.layers.0.self_attn.q_proj.weight",
                Dtype::Bf16,
                &[4096, 2048],
            ),
        ];
        for (name, d, shape) in ok {
            if let Some(no) = tensor(&c, name, *d, shape) {
                panic!("refused {name}: {no}");
            }
        }
        let refused: &[(&str, Dtype, &[usize])] = &[
            (
                "model.layers.0.mlp.experts.128.up_proj.weight",
                Dtype::U32,
                &[768, 256],
            ),
            (
                "model.layers.0.mlp.experts.0.up_proj.weight",
                Dtype::U32,
                &[768, 512],
            ),
            (
                "model.layers.0.mlp.experts.0.up_proj.scales",
                Dtype::Bf16,
                &[768, 24],
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                Dtype::U32,
                &[6144, 256],
            ),
            (
                "model.layers.0.mlp.shared_expert.gate_proj.weight",
                Dtype::U32,
                &[5632, 256],
            ),
            ("model.layers.0.self_attn.q_norm.weight", Dtype::U32, &[128]),
            (
                "model.layers.3.mlp.switch_mlp.up_proj.weight",
                Dtype::U32,
                &[64, 768, 256],
            ),
        ];
        for (name, d, shape) in refused {
            assert!(tensor(&c, name, *d, shape).is_some(), "{name}");
        }
    }
}
