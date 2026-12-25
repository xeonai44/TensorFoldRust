//! The checkpoint's config.json against what the CUDA path is built for:
//! another shape or setting is refused at load.
//!
//! Port of `zig/src/families/flashnext/cuda_config.zig` (the pure config
//! admission and the directory reader; the GPU kernels' `isTfq3` probe is
//! reproduced from the sidecar files' headers).

use crate::cuda_widths::{self as widths, Selected, Widths};
use serde_json::{Map, Value};
use std::path::Path;

// The compiled `cuda_prompt_wt` / `cuda_gdn` / `geometry.today` constants.
const LAYERS_N: i64 = 48;
const DIMS: i64 = 2560;
const VOCAB: i64 = 248320;
const Q_HEADS: i64 = 24;
const KV_HEADS: i64 = 2;
const HEAD_DIM: i64 = 256;
const EXPERTS_N: i64 = 512;
const MOE_W: i64 = 640;
const STREAMS: i64 = 4;
const LOW: i64 = 320;
const GDN_NK: i64 = 16;
const GDN_NV: i64 = 48;
const GDN_DK: i64 = 128;
const GDN_DV: i64 = 128;
const GDN_TAPS: i64 = 4;
const INDEX_HEADS: i64 = 4;
const INDEX_DIM: i64 = 128;
const INDEX_RATIO: i64 = 4;
const INDEX_TOP: i64 = 512;
const HALF: i64 = 32;
const PLE_LAYER: usize = 1;
const WT_EPS: f32 = 1e-6;

/// RoPE's base: Scratch.inv's 10,000,000 (the Python engine's default when
/// the config names none) (cuda_config.zig:29 rope_theta).
pub const ROPE_THETA: f64 = 10_000_000.0;
/// The rotated share of a head: 64 of 256 features, `wt.half` pairs
/// (cuda_config.zig:31 partial_rotary).
pub const PARTIAL_ROTARY: f64 = (2 * HALF) as f64 / HEAD_DIM as f64;

/// One config field and the value the kernels and buffers assume
/// (cuda_config.zig:10 Want).
struct Want {
    name: &'static str,
    value: i64,
}

const SHAPES: [Want; 20] = [
    Want { name: "hidden_size", value: DIMS },
    Want { name: "num_hidden_layers", value: LAYERS_N },
    Want { name: "full_attention_interval", value: 4 },
    Want { name: "vocab_size", value: VOCAB },
    Want { name: "num_attention_heads", value: Q_HEADS },
    Want { name: "num_key_value_heads", value: KV_HEADS },
    Want { name: "head_dim", value: HEAD_DIM },
    Want { name: "num_experts", value: EXPERTS_N },
    Want { name: "moe_intermediate_size", value: MOE_W },
    Want { name: "hc_count", value: STREAMS },
    Want { name: "hc_lowrank", value: LOW },
    Want { name: "linear_num_key_heads", value: GDN_NK },
    Want { name: "linear_num_value_heads", value: GDN_NV },
    Want { name: "linear_key_head_dim", value: GDN_DK },
    Want { name: "linear_value_head_dim", value: GDN_DV },
    Want { name: "linear_conv_kernel_dim", value: GDN_TAPS },
    Want { name: "indexer_n_heads", value: INDEX_HEADS },
    Want { name: "indexer_head_dim", value: INDEX_DIM },
    Want { name: "indexer_compress_ratio", value: INDEX_RATIO },
    Want { name: "mtp_num_hidden_layers", value: 1 },
];


#[allow(dead_code)] // upstream's Fixed union carries a float arm no row uses yet
enum FixedValue {
    Int(i64),
    Float(f64),
    Word(&'static str),
    Flag(bool),
}

struct Fixed {
    name: &'static str,
    value: FixedValue,
}

/// The text config's semantic settings the evaluation hard-codes (norms,
/// gates, activations, layer roles, n-grams) (cuda_config.zig:37 fixed).
const FIXED: [Fixed; 13] = [
    Fixed { name: "output_gate_type", value: FixedValue::Word("sigmoid") },
    Fixed { name: "hidden_act", value: FixedValue::Word("silu") },
    Fixed { name: "attention_bias", value: FixedValue::Flag(false) },
    Fixed { name: "attn_output_gate", value: FixedValue::Flag(true) },
    Fixed { name: "norm_topk_prob", value: FixedValue::Flag(true) },
    Fixed { name: "mamba_ssm_dtype", value: FixedValue::Word("float32") },
    Fixed { name: "tie_word_embeddings", value: FixedValue::Flag(false) },
    Fixed { name: "mtp_use_dedicated_embeddings", value: FixedValue::Flag(false) },
    Fixed { name: "indexer_budget", value: FixedValue::Int(INDEX_TOP * INDEX_RATIO) },
    Fixed { name: "indexer_kv_heads", value: FixedValue::Int(1) },
    Fixed { name: "ple_embed_dim", value: FixedValue::Int(DIMS) },
    Fixed { name: "ple_conv_kernel_size", value: FixedValue::Int(4) },
    Fixed { name: "ngram_size", value: FixedValue::Int(3) },
];

fn int(o: &Map<String, Value>, name: &str) -> Option<i64> {
    o.get(name)?.as_i64()
}

fn float(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn object<'a>(o: &'a Map<String, Value>, name: &str) -> Option<&'a Map<String, Value>> {
    o.get(name)?.as_object()
}

/// A value present and not null.
fn given<'a>(o: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    let v = o.get(name)?;
    (!v.is_null()).then_some(v)
}

fn holds(v: &Value, want: &FixedValue) -> bool {
    match want {
        FixedValue::Int(i) => v.as_i64() == Some(*i),
        FixedValue::Float(f) => float(v) == Some(*f),
        FixedValue::Word(w) => v.as_str() == Some(*w),
        FixedValue::Flag(b) => v.as_bool() == Some(*b),
    }
}

/// The first config value that differs from what the CUDA path serves, or
/// null when every one matches (cuda_config.zig:94 mismatch).
pub fn mismatch(text: &Map<String, Value>, quant: Option<&Map<String, Value>>) -> Option<&'static str> {
    let Some(q) = quant else {
        return Some("quantization");
    };
    if int(q, "bits") != Some(4) {
        return Some("quantization.bits");
    }
    if int(q, "group_size") != Some(32) {
        return Some("quantization.group_size");
    }
    if let Some(m) = q.get("mode")
        && m.as_str() != Some("affine")
    {
        return Some("quantization.mode");
    }
    if let Some(field) = geometry(text) {
        return Some(field);
    }
    // the MLX path's experts and captured kernels route top-10 with a 640-wide shared expert only
    match widths_of(text) {
        Selected::Widths(w) if w.is_default() => None,
        _ => Some("num_experts_per_tok"),
    }
}

/// The routing and shared widths `text` names: a supported shape, or the
/// field whose value has none (cuda_config.zig:105 widthsOf).
pub fn widths_of(text: &Map<String, Value>) -> Selected {
    widths::select(
        int(text, "num_experts_per_tok"),
        int(text, "shared_expert_intermediate_size"),
        int(text, widths::LEARNED_KEY).unwrap_or(0),
    )
}

fn geometry(text: &Map<String, Value>) -> Option<&'static str> {
    let learned = int(text, widths::LEARNED_KEY).unwrap_or(0);
    if !widths::learned_ok(learned) {
        return Some(widths::LEARNED_KEY);
    }
    for w in &SHAPES {
        if int(text, w.name) != Some(w.value) {
            return Some(w.name);
        }
    }
    if let Selected::Field(field) = widths_of(text) {
        return Some(field);
    }
    semantics(text)
}

/// What a checked config.json selects (cuda_config.zig:120 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Affine,
    Modelopt,
    Tfq3,
}

fn tfq3_mismatch(text: &Map<String, Value>, quant: Option<&Map<String, Value>>) -> Option<&'static str> {
    if let Some(q) = quant {
        let bits = int(q, "bits")?;
        if bits != 4 && bits != 8 {
            return Some("quantization.bits");
        }
        if int(q, "group_size") != Some(32) {
            return Some("quantization.group_size");
        }
        if let Some(m) = q.get("mode")
            && m.as_str() != Some("affine")
        {
            return Some("quantization.mode");
        }
    }
    geometry(text)
}

fn projection(q: &Map<String, Value>, name: &str, algo: &str, group: i64) -> bool {
    let Some(p) = object(q, name) else {
        return false;
    };
    let Some(quant_algo) = p.get("quant_algo") else {
        return false;
    };
    quant_algo.as_str() == Some(algo) && int(p, "group_size") == Some(group)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeFormat {
    Bf16,
    Mxfp8,
    Nvfp4,
}

fn entry_format(entries: &Map<String, Value>, name: &str) -> Option<NativeFormat> {
    if entries.get(name).is_none() {
        return Some(NativeFormat::Bf16);
    }
    if projection(entries, name, "MXFP8", 32) {
        return Some(NativeFormat::Mxfp8);
    }
    if projection(entries, name, "NVFP4", 16) {
        return Some(NativeFormat::Nvfp4);
    }
    None
}

/// `modeloptMismatch` over the quantization_config object
/// (cuda_config.zig:147).
pub fn modelopt_mismatch(text: &Map<String, Value>, quant: &Map<String, Value>) -> Option<&'static str> {
    let Some(qm) = quant.get("quant_method") else {
        return Some("quantization_config.quant_method");
    };
    if !holds(qm, &FixedValue::Word("modelopt")) {
        return Some("quantization_config.quant_method");
    }
    let Some(qa) = quant.get("quant_algo") else {
        return Some("quantization_config.quant_algo");
    };
    if !holds(qa, &FixedValue::Word("MIXED_PRECISION")) {
        return Some("quantization_config.quant_algo");
    }
    if given(quant, "kv_cache_quant_algo").is_some() {
        return Some("quantization_config.kv_cache_quant_algo");
    }
    if let Some(field) = geometry(text) {
        return Some(field);
    }
    let Some(entries) = object(quant, "quantized_layers") else {
        return Some("quantization_config.quantized_layers");
    };
    for layer in 0..LAYERS_N as usize {
        let routed = format!("model.language_model.layers.{layer}.mlp.experts");
        if !projection(entries, &routed, "NVFP4", 16) {
            return Some("quantization_config.routed_experts");
        }
        let p = object(entries, &routed).expect("projection checked it");
        if let Some(encoding) = given(p, "weight_scale_encoding")
            && !holds(encoding, &FixedValue::Word("csf"))
        {
            return Some("quantization_config.weight_scale_encoding");
        }
        for part in ["gate_proj", "up_proj", "down_proj"] {
            if declared(entries, layer, "mlp.shared_expert", &[part]).is_none() {
                return Some("quantization_config.shared_expert");
            }
        }
        let linear = linear_layer(layer);
        let prefix = if linear { "linear_attn" } else { "self_attn" };
        let stitched: &[&str] = if linear {
            &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
        } else {
            &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
        };
        if declared(entries, layer, prefix, stitched).is_none() {
            return Some("quantization_config.attention_projection");
        }
        let out = if linear { "out_proj" } else { "o_proj" };
        if declared(entries, layer, prefix, &[out]).is_none() {
            return Some("quantization_config.attention_projection");
        }
        for hc_kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
            if !layer_hc_ok(entries, layer, hc_kind) {
                return Some("quantization_config.hyper_connection");
            }
        }
    }
    if !hc_ok(
        entries,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down",
        None,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
    ) {
        return Some("quantization_config.hyper_connection");
    }
    if !head_ok(entries) {
        return Some("quantization_config.lm_head");
    }
    for part in ["key_proj", "value_proj"] {
        if declared(entries, PLE_LAYER, "ple", &[part]).is_none() {
            return Some("quantization_config.ple_projection");
        }
    }
    None
}

/// One projection's parts: all BF16 (unlisted), MXFP8/32, or NVFP4/16; null
/// when mixed or another format (cuda_config.zig:197 declared).
fn declared(
    entries: &Map<String, Value>,
    layer: usize,
    prefix: &str,
    parts: &[&str],
) -> Option<NativeFormat> {
    let mut kind: Option<NativeFormat> = None;
    for part in parts {
        let name = format!("model.language_model.layers.{layer}.{prefix}.{part}");
        let fmt = entry_format(entries, &name)?;
        if let Some(prev) = kind {
            if prev != fmt {
                return None;
            }
        } else {
            kind = Some(fmt);
        }
    }
    kind
}

fn hc_ok(entries: &Map<String, Value>, down: &str, inject: Option<&str>, up: &str) -> bool {
    let Some(df) = entry_format(entries, down) else {
        return false;
    };
    if let Some(inj) = inject {
        let Some(ifmt) = entry_format(entries, inj) else {
            return false;
        };
        if ifmt != df {
            return false;
        }
    }
    let Some(uf) = entry_format(entries, up) else {
        return false;
    };
    df != NativeFormat::Bf16 || uf == NativeFormat::Bf16
}

fn layer_hc_ok(entries: &Map<String, Value>, layer: usize, kind: &str) -> bool {
    let down = format!(
        "model.language_model.layers.{layer}.{kind}.input_mix_weight_down"
    );
    let inj = format!("model.language_model.layers.{layer}.{kind}.block_inject_weight");
    let up = format!("model.language_model.layers.{layer}.{kind}.input_mix_weight_up");
    hc_ok(entries, &down, Some(&inj), &up)
}

fn head_ok(entries: &Map<String, Value>) -> bool {
    let short = entries.get("lm_head").is_some();
    let full = entries.get("language_model.lm_head").is_some();
    let Some(sf) = entry_format(entries, "lm_head") else {
        return false;
    };
    let Some(ff) = entry_format(entries, "language_model.lm_head") else {
        return false;
    };
    !short || !full || sf == ff
}

/// The first semantic setting the kernels would ignore: eps, RoPE, gates,
/// activations, layer roles, the head's layer (cuda_config.zig:224 semantics).
pub fn semantics(text: &Map<String, Value>) -> Option<&'static str> {
    let Some(eps_val) = given(text, "rms_norm_eps") else {
        return Some("rms_norm_eps");
    };
    let Some(eps) = float(eps_val) else {
        return Some("rms_norm_eps");
    };
    if eps as f32 != WT_EPS {
        return Some("rms_norm_eps");
    }
    for f in &FIXED {
        if let Some(v) = given(text, f.name)
            && !holds(v, &f.value)
        {
            return Some(f.name);
        }
    }
    if let Some(field) = rope(text) {
        return Some(field);
    }
    if let Some(v) = given(text, "layer_types") {
        let Some(items) = v.as_array() else {
            return Some("layer_types");
        };
        if items.len() != LAYERS_N as usize {
            return Some("layer_types");
        }
        for (kind, i) in items.iter().zip(0..) {
            let want = if linear_layer(i) {
                "linear_attention"
            } else {
                "full_attention"
            };
            if !holds(kind, &FixedValue::Word(want)) {
                return Some("layer_types");
            }
        }
    }
    let Some(ple) = given(text, "ple_layer_ids") else {
        return Some("ple_layer_ids");
    };
    let Some(ple_items) = ple.as_array() else {
        return Some("ple_layer_ids");
    };
    if ple_items.len() != 1
        || !holds(&ple_items[0], &FixedValue::Int((PLE_LAYER + 1) as i64))
    {
        return Some("ple_layer_ids");
    }
    if let Some(m) = object(text, "mtp") {
        if let Some(v) = given(m, "rope_theta")
            && float(v) != Some(ROPE_THETA)
        {
            return Some("mtp.rope_theta");
        }
        if let Some(v) = given(m, "num_hidden_layers")
            && !holds(v, &FixedValue::Int(1))
        {
            return Some("mtp.num_hidden_layers");
        }
        if let Some(v) = given(m, "layer_types") {
            let Some(items) = v.as_array() else {
                return Some("mtp.layer_types");
            };
            if items.len() != 1 || !holds(&items[0], &FixedValue::Word("full_attention")) {
                return Some("mtp.layer_types");
            }
        }
    }
    None
}

/// Whether `layer` is a linear-attention layer (`wt.linearLayer`).
fn linear_layer(layer: usize) -> bool {
    layer % 4 != 3
}

/// RoPE as the kernels apply it: base 10,000,000 on 64 of 256 features, no
/// scaling (text positions only) (cuda_config.zig:253 rope).
fn rope(text: &Map<String, Value>) -> Option<&'static str> {
    if given(text, "rope_scaling").is_some() {
        return Some("rope_scaling");
    }
    let params = object(text, "rope_parameters");
    let theta = params
        .and_then(|p| given(p, "rope_theta"))
        .or_else(|| given(text, "rope_theta"));
    if let Some(v) = theta
        && float(v) != Some(ROPE_THETA)
    {
        return Some("rope_theta");
    }
    let partial = params
        .and_then(|p| given(p, "partial_rotary_factor"))
        .or_else(|| given(text, "partial_rotary_factor"));
    if let Some(v) = partial
        && float(v) != Some(PARTIAL_ROTARY)
    {
        return Some("partial_rotary_factor");
    }
    let p = params?;
    for name in ["rope_type", "type"] {
        if let Some(v) = given(p, name)
            && !holds(v, &FixedValue::Word("default"))
        {
            return Some("rope_parameters.rope_type");
        }
    }
    if let Some(v) = given(p, "factor")
        && float(v) != Some(1.0)
    {
        return Some("rope_parameters.factor");
    }
    None
}

/// Why the directory reader refused (an IO/parse error propagates, as
/// upstream's anyerror).
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(serde_json::Error),
    UnsupportedCheckpoint,
    /// A selected field refused at the width lookup (`widthsIn`).
    UnsupportedWidth(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Json(e) => write!(f, "{e}"),
            Error::UnsupportedCheckpoint => f.write_str("UnsupportedCheckpoint"),
            Error::UnsupportedWidth(field) => f.write_str(field),
        }
    }
}

impl std::error::Error for Error {}

/// What a checked config.json selects: the quantization's mode and the
/// routing and shared widths (cuda_config.zig:275 Checked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checked {
    pub mode: Mode,
    pub widths: Widths,
}

/// Reads `dir`/config.json; error.UnsupportedCheckpoint names the field in a
/// log line when one differs (cuda_config.zig:263 check).
pub fn check(dir: &Path) -> Result<(), Error> {
    read(dir).map(|_| ())
}

/// `read`'s mode alone (cuda_config.zig:267 mode).
pub fn mode(dir: &Path) -> Result<Mode, Error> {
    read(dir).map(|c| c.mode)
}

/// What a checked config.json selects (cuda_config.zig:274 read).
pub fn read(dir: &Path) -> Result<Checked, Error> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(Error::Io)?;
    let parsed: Value = serde_json::from_slice(&bytes).map_err(Error::Json)?;
    let Some(root) = parsed.as_object() else {
        return Err(Error::UnsupportedCheckpoint);
    };
    let text = text_of(root);
    let quant = root.get("quantization").and_then(Value::as_object);
    let is_tfq3 = is_tfq3(dir);
    let selected = if is_tfq3 {
        Mode::Tfq3
    } else if quant.is_some() {
        Mode::Affine
    } else {
        Mode::Modelopt
    };
    let field = match selected {
        Mode::Tfq3 => tfq3_mismatch(text, quant),
        Mode::Affine => mismatch(text, quant),
        Mode::Modelopt => match object(root, "quantization_config") {
            Some(q) => modelopt_mismatch(text, q),
            None => Some("quantization"),
        },
    };
    let field = field.or_else(|| match given(root, "tie_word_embeddings") {
        Some(v) if !holds(v, &FixedValue::Flag(false)) => Some("tie_word_embeddings"),
        _ => None,
    });
    if let Some(field) = field {
        eprintln!(
            "flashnext: config.json's {field} differs from the supported Flash Next CUDA layout"
        );
        return Err(Error::UnsupportedCheckpoint);
    }
    match widths_of(text) {
        Selected::Widths(w) => Ok(Checked {
            mode: selected,
            widths: w,
        }),
        Selected::Field(_) => Err(Error::UnsupportedCheckpoint),
    }
}

/// The routing and shared widths `dir`/config.json selects; a width outside
/// the supported list is refused by name (cuda_config.zig:296 widthsIn).
pub fn widths_in(dir: &Path) -> Result<Widths, Error> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(Error::Io)?;
    let parsed: Value = serde_json::from_slice(&bytes).map_err(Error::Json)?;
    let Some(root) = parsed.as_object() else {
        return Err(Error::UnsupportedCheckpoint);
    };
    match widths_of(text_of(root)) {
        Selected::Widths(w) => Ok(w),
        Selected::Field(field) => {
            eprintln!(
                "flashnext: config.json's {field} differs from the supported Flash Next CUDA layout"
            );
            Err(Error::UnsupportedWidth(field))
        }
    }
}

fn text_of(root: &Map<String, Value>) -> &Map<String, Value> {
    match root.get("text_config").and_then(Value::as_object) {
        Some(t) => t,
        None => root,
    }
}

/// The TFQ3/TFQ4/TFQ5 sidecar probe `cuda_tfq3.isTfq3` makes: TFQ5's
/// `pw_v5_tables.bin` with layer 0's shard, or TFQ3/4's tables with
/// `layer_00.tffpw` advertising records (tfq3_format.zig:231-265,
/// tfq5_moe.zig:80-100).
fn is_tfq3(dir: &Path) -> bool {
    let has_v5 = dir.join("pw_v5_tables.bin").exists();
    if has_v5
        && (dir.join("moe_L00.tffp5").exists() || dir.join("moe_L0.tffp5").exists())
    {
        return true;
    }
    let has_tbl = dir.join("pw_v3_tables.bin").exists()
        || dir.join("pw_v4_e8p_tables.bin").exists();
    if !has_tbl {
        return false;
    }
    let path = dir.join("layer_00.tffpw");
    let Ok(f) = std::fs::read(&path) else {
        return false;
    };
    if f.len() < 16 {
        return false;
    }
    let magic = u32::from_le_bytes(f[0..4].try_into().expect("4 bytes"));
    let version = u32::from_le_bytes(f[4..8].try_into().expect("4 bytes"));
    let count = u32::from_le_bytes(f[12..16].try_into().expect("4 bytes"));
    magic == tensorfold_core::tfq3_format::MAGIC_LAYER
        && version == tensorfold_core::tfq3_format::FORMAT_VERSION
        && count != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-flashnext-{tag}-{}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn obj() -> Map<String, Value> {
        Map::new()
    }

    fn quant_entry(algo: &str, group: i64) -> Value {
        json!({"quant_algo": algo, "group_size": group})
    }

    fn add_layer_part(
        entries: &mut Map<String, Value>,
        layer: usize,
        prefix: &str,
        part: &str,
        algo: &str,
        group: i64,
    ) {
        let name = format!("model.language_model.layers.{layer}.{prefix}.{part}");
        entries.insert(name, quant_entry(algo, group));
    }

    fn add_mxfp8(entries: &mut Map<String, Value>, layer: usize, prefix: &str, part: &str) {
        add_layer_part(entries, layer, prefix, part, "MXFP8", 32);
    }

    fn add_nvfp4(entries: &mut Map<String, Value>, layer: usize, prefix: &str, part: &str) {
        add_layer_part(entries, layer, prefix, part, "NVFP4", 16);
    }

    fn add_q2_full_layers(
        entries: &mut Map<String, Value>,
        hc_algo: &str,
        hc_group: i64,
        head_algo: &str,
        head_group: i64,
    ) {
        for layer in 0..LAYERS_N as usize {
            let routed = format!("model.language_model.layers.{layer}.mlp.experts");
            entries.insert(routed, quant_entry("NVFP4", 16));
            let linear = linear_layer(layer);
            let prefix = if linear { "linear_attn" } else { "self_attn" };
            let parts: &[&str] = if linear {
                &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
            } else {
                &[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "indexer.index_qk_proj",
                    "o_proj",
                ]
            };
            for part in parts {
                add_nvfp4(entries, layer, prefix, part);
            }
            for part in ["gate_proj", "up_proj", "down_proj"] {
                add_nvfp4(entries, layer, "mlp.shared_expert", part);
            }
            for hc_kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
                for part in [
                    "input_mix_weight_down",
                    "block_inject_weight",
                    "input_mix_weight_up",
                ] {
                    add_layer_part(entries, layer, hc_kind, part, hc_algo, hc_group);
                }
            }
        }
        entries.insert("lm_head".to_string(), quant_entry(head_algo, head_group));
    }

    /// The served config's text fields, as the checked-in checkpoint has
    /// them (cuda_config_test.zig:13 served).
    fn served() -> Map<String, Value> {
        let mut text = obj();
        for w in &SHAPES {
            text.insert(w.name.to_string(), json!(w.value));
        }
        text.insert("num_experts_per_tok".to_string(), json!(widths::DEFAULT.top_k));
        text.insert(
            "shared_expert_intermediate_size".to_string(),
            json!(widths::DEFAULT.shared),
        );
        text.insert("rms_norm_eps".to_string(), json!(1e-6));
        text.insert("output_gate_type".to_string(), json!("sigmoid"));
        text.insert("hidden_act".to_string(), json!("silu"));
        text.insert("attention_bias".to_string(), json!(false));
        text.insert("partial_rotary_factor".to_string(), json!(0.25));
        text.insert("indexer_budget".to_string(), json!(2048));
        text.insert("ple_conv_kernel_size".to_string(), json!(4));
        text.insert("ngram_size".to_string(), json!(3));
        let kinds: Vec<Value> = (0..LAYERS_N as usize)
            .map(|i| {
                json!(if linear_layer(i) {
                    "linear_attention"
                } else {
                    "full_attention"
                })
            })
            .collect();
        text.insert("layer_types".to_string(), Value::Array(kinds));
        text.insert("ple_layer_ids".to_string(), json!([2]));
        let rope_params = json!({
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
            "type": "default",
        });
        text.insert("rope_parameters".to_string(), rope_params);
        text.insert(
            "mtp".to_string(),
            json!({"rope_theta": 10_000_000}),
        );
        text
    }

    /// Upstream cuda_config_test.zig:124's test.
    #[test]
    fn mixed_precision_requires_every_routed_shared_and_attention_declaration_and_refuses_altered_formats()
    {
        let text = served();
        let mut entries = obj();
        for layer in 0..LAYERS_N as usize {
            let routed = format!("model.language_model.layers.{layer}.mlp.experts");
            entries.insert(
                routed,
                json!({"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf"}),
            );
            let linear = linear_layer(layer);
            let prefix = if linear { "linear_attn" } else { "self_attn" };
            let parts: &[&str] = if linear {
                &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
            } else {
                &[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "indexer.index_qk_proj",
                    "o_proj",
                ]
            };
            for part in parts {
                add_mxfp8(&mut entries, layer, prefix, part);
            }
            for part in ["gate_proj", "up_proj", "down_proj"] {
                add_mxfp8(&mut entries, layer, "mlp.shared_expert", part);
            }
        }
        let mut quant = obj();
        quant.insert("quant_method".to_string(), json!("modelopt"));
        quant.insert("quant_algo".to_string(), json!("MIXED_PRECISION"));
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);
        let cases = [
            (
                "model.language_model.layers.47.mlp.experts",
                "group_size",
                json!(32),
                "quantization_config.routed_experts",
            ),
            (
                "model.language_model.layers.0.mlp.experts",
                "weight_scale_encoding",
                json!("other"),
                "quantization_config.weight_scale_encoding",
            ),
            (
                "model.language_model.layers.17.mlp.shared_expert.down_proj",
                "quant_algo",
                json!("NVFP4"),
                "quantization_config.shared_expert",
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_b",
                "group_size",
                json!(16),
                "quantization_config.attention_projection",
            ),
            (
                "model.language_model.layers.47.self_attn.indexer.index_qk_proj",
                "quant_algo",
                json!("FP8"),
                "quantization_config.attention_projection",
            ),
        ];
        for (name, field, value, refused) in cases {
            let original = entries
                .get_mut(name)
                .and_then(Value::as_object_mut)
                .and_then(|o| o.insert(field.to_string(), value))
                .unwrap();
            quant.insert(
                "quantized_layers".to_string(),
                Value::Object(entries.clone()),
            );
            assert_eq!(modelopt_mismatch(&text, &quant), Some(refused));
            entries
                .get_mut(name)
                .and_then(Value::as_object_mut)
                .unwrap()
                .insert(field.to_string(), original);
        }
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        quant.insert("kv_cache_quant_algo".to_string(), json!("FP8"));
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.kv_cache_quant_algo")
        );
        quant.insert("kv_cache_quant_algo".to_string(), Value::Null);
        assert_eq!(modelopt_mismatch(&text, &quant), None);
        // a projection loaded alone may be BF16 (unlisted); a stitched group may not mix MXFP8 and BF16 parts
        entries.remove("model.language_model.layers.47.self_attn.o_proj");
        entries.remove("model.language_model.layers.3.mlp.shared_expert.up_proj");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);
        entries.remove("model.language_model.layers.47.self_attn.k_proj");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.attention_projection")
        );
        add_mxfp8(&mut entries, 47, "self_attn", "k_proj");
        entries.remove("model.language_model.layers.0.linear_attn.in_proj_a");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.attention_projection")
        );
    }

    /// Upstream cuda_config_test.zig:191's test.
    #[test]
    fn nvidias_nvfp4_layout_passes_nvfp4_16_shared_projection_passes_and_unsupported_formats_are_refused()
    {
        let text = served();
        let mut entries = obj();
        for layer in 0..LAYERS_N as usize {
            entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts"),
                quant_entry("NVFP4", 16),
            );
        }
        let mut quant = obj();
        quant.insert("quant_method".to_string(), json!("modelopt"));
        quant.insert("quant_algo".to_string(), json!("MIXED_PRECISION"));
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);
        // NVFP4 group-16 on a shared projection is supported by the native loader
        add_nvfp4(&mut entries, 5, "mlp.shared_expert", "gate_proj");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);
        // unsupported format or wrong group_size on a shared projection is still refused
        add_layer_part(
            &mut entries,
            5,
            "mlp.shared_expert",
            "gate_proj",
            "FP8",
            128,
        );
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.shared_expert")
        );
        add_layer_part(&mut entries, 5, "mlp.shared_expert", "gate_proj", "NVFP4", 32);
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.shared_expert")
        );
    }

    /// Upstream cuda_config_test.zig:243's test.
    #[test]
    fn q2_full_and_all_nvfp4_declarations_pass_native_config_read_admission_while_mixed_groups_and_bad_hc_or_head_fail_by_name()
    {
        let mut text = served();
        let mut entries = obj();
        add_q2_full_layers(&mut entries, "MXFP8", 32, "MXFP8", 32);
        let mut quant = obj();
        quant.insert("quant_method".to_string(), json!("modelopt"));
        quant.insert("quant_algo".to_string(), json!("MIXED_PRECISION"));
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);

        // End-to-end config.read on a serialized config.json in tmpDir.
        let root = json!({
            "text_config": Value::Object(text.clone()),
            "quantization_config": Value::Object(quant.clone()),
            "tie_word_embeddings": false,
        });
        let tmp = TempDir::new("read");
        std::fs::write(tmp.path().join("config.json"), serde_json::to_vec(&root).unwrap())
            .unwrap();
        let checked = read(tmp.path()).unwrap();
        assert_eq!(checked.mode, Mode::Modelopt);
        assert_eq!(checked.widths, widths::DEFAULT);

        // All-NVFP4 (including HC, hyper_connection_mixer, language_model.lm_head alias, and PLE projections) passes.
        let mut all_nv = obj();
        add_q2_full_layers(&mut all_nv, "NVFP4", 16, "NVFP4", 16);
        all_nv.insert(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down".to_string(),
            quant_entry("NVFP4", 16),
        );
        all_nv.insert(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up".to_string(),
            quant_entry("MXFP8", 32),
        );
        all_nv.insert("language_model.lm_head".to_string(), quant_entry("NVFP4", 16));
        add_nvfp4(&mut all_nv, PLE_LAYER, "ple", "key_proj");
        add_mxfp8(&mut all_nv, PLE_LAYER, "ple", "value_proj");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(all_nv.clone()),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);

        // Stitched NVFP4+MXFP8 or NVFP4+BF16 groups must be refused.
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        add_mxfp8(&mut entries, 0, "linear_attn", "in_proj_z");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.attention_projection")
        );
        add_nvfp4(&mut entries, 0, "linear_attn", "in_proj_z");
        entries.remove("model.language_model.layers.3.self_attn.v_proj");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.attention_projection")
        );
        add_nvfp4(&mut entries, 3, "self_attn", "v_proj");

        // Hyper-connection refusals: mixed down+inject, BF16 down with quantized up, bad mixer format.
        entries.remove("model.language_model.layers.0.attn_hyper_connection.block_inject_weight");
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.hyper_connection")
        );
        entries.remove(
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        );
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.hyper_connection")
        );
        add_mxfp8(&mut entries, 0, "attn_hyper_connection", "input_mix_weight_down");
        add_mxfp8(&mut entries, 0, "attn_hyper_connection", "block_inject_weight");
        entries.insert(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up".to_string(),
            quant_entry("MXFP8", 32),
        );
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.hyper_connection")
        );
        entries.remove(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        );

        // lm_head and PLE refusals.
        entries.insert("lm_head".to_string(), quant_entry("FP8", 128));
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.lm_head")
        );
        entries.insert("lm_head".to_string(), quant_entry("MXFP8", 32));
        entries.insert("language_model.lm_head".to_string(), quant_entry("NVFP4", 16));
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.lm_head")
        );
        entries.remove("language_model.lm_head");
        add_layer_part(&mut entries, PLE_LAYER, "ple", "key_proj", "FP8", 128);
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries.clone()),
        );
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("quantization_config.ple_projection")
        );
        entries.remove(&format!(
            "model.language_model.layers.{PLE_LAYER}.ple.key_proj"
        ));
        quant.insert(
            "quantized_layers".to_string(),
            Value::Object(entries),
        );
        assert_eq!(modelopt_mismatch(&text, &quant), None);

        // A 2048-wide checkpoint shape (Qwen4-35B-A3B) is still refused on this fixed 2560-wide path.
        text.insert("hidden_size".to_string(), json!(2048));
        assert_eq!(
            modelopt_mismatch(&text, &quant),
            Some("hidden_size")
        );
    }

    /// Upstream cuda_config_test.zig:383's test.
    #[test]
    fn the_served_shapes_pass_and_a_6_bit_checkpoint_or_another_width_is_named() {
        let mut text = served();
        let mut quant = obj();
        quant.insert("bits".to_string(), json!(4));
        quant.insert("group_size".to_string(), json!(32));
        assert_eq!(mismatch(&text, Some(&quant)), None);
        quant.insert("bits".to_string(), json!(6));
        assert_eq!(mismatch(&text, Some(&quant)), Some("quantization.bits"));
        quant.insert("bits".to_string(), json!(4));
        text.insert("hidden_size".to_string(), json!(4096));
        assert_eq!(mismatch(&text, Some(&quant)), Some("hidden_size"));
        assert_eq!(mismatch(&text, None), Some("quantization"));
    }

    /// Upstream cuda_config_test.zig:410's test.
    #[test]
    fn a_top_5_config_with_a_1280_wide_shared_expert_selects_that_shape_and_the_mlx_path_refuses_it_by_name()
    {
        let mut text = served();
        assert_eq!(widths_of(&text), Selected::Widths(widths::DEFAULT));
        text.insert("num_experts_per_tok".to_string(), json!(5));
        text.insert("shared_expert_intermediate_size".to_string(), json!(1280));
        assert_eq!(geometry(&text), None);
        assert_eq!(
            widths_of(&text),
            Selected::Widths(Widths {
                top_k: 5,
                shared: 1280
            })
        );
        let mut quant = obj();
        quant.insert("bits".to_string(), json!(4));
        quant.insert("group_size".to_string(), json!(32));
        assert_eq!(
            mismatch(&text, Some(&quant)),
            Some("num_experts_per_tok")
        );
        text.insert("shared_expert_intermediate_size".to_string(), json!(640));
        assert_eq!(
            geometry(&text),
            Some("shared_expert_intermediate_size")
        );
        text.insert("num_experts_per_tok".to_string(), json!(8));
        assert_eq!(geometry(&text), Some("num_experts_per_tok"));
    }

    /// Upstream cuda_config_test.zig:434's test.
    #[test]
    fn a_taught_folders_wider_shared_expert_passes_with_its_pockets_count_and_not_without_it() {
        let mut text = served();
        let mut quant = obj();
        quant.insert("bits".to_string(), json!(4));
        quant.insert("group_size".to_string(), json!(32));
        text.insert(
            "shared_expert_intermediate_size".to_string(),
            json!(MOE_W as usize + 64),
        );
        assert_eq!(
            mismatch(&text, Some(&quant)),
            Some("shared_expert_intermediate_size")
        );
        text.insert(widths::LEARNED_KEY.to_string(), json!(64));
        assert_eq!(mismatch(&text, Some(&quant)), None);
        text.insert(widths::LEARNED_KEY.to_string(), json!(40));
        assert_eq!(mismatch(&text, Some(&quant)), Some(widths::LEARNED_KEY));
    }

    /// Upstream cuda_config_test.zig:451's test.
    #[test]
    fn the_standalone_width_read_takes_a_taught_pocket_count_and_its_selection_refuses_the_signed_maximum()
    {
        let tmp = TempDir::new("widths");
        let taught = r#"{"text_config": {"num_experts_per_tok": 10, "shared_expert_intermediate_size": 704, "tensorfold_learned_neurons": 64}}"#;
        std::fs::write(tmp.path().join("config.json"), taught).unwrap();
        assert_eq!(widths_in(tmp.path()).unwrap(), widths::DEFAULT);
        let parsed: Value = serde_json::from_str(
            r#"{"num_experts_per_tok": 10, "shared_expert_intermediate_size": 640, "tensorfold_learned_neurons": 9223372036854775807}"#,
        )
        .unwrap();
        assert_eq!(
            widths_of(parsed.as_object().unwrap()),
            Selected::Field(widths::LEARNED_KEY)
        );
    }

    /// Upstream cuda_config_test.zig:479's test.
    #[test]
    fn a_changed_epsilon_rope_gate_activation_or_layer_role_is_refused_by_name() {
        let changes: Vec<(&str, Value, &str)> = vec![
            ("rms_norm_eps", json!(1e-5), "rms_norm_eps"),
            ("output_gate_type", json!("silu"), "output_gate_type"),
            ("hidden_act", json!("gelu"), "hidden_act"),
            ("attention_bias", json!(true), "attention_bias"),
            ("attn_output_gate", json!(false), "attn_output_gate"),
            ("norm_topk_prob", json!(false), "norm_topk_prob"),
            ("rope_scaling", json!("yarn"), "rope_scaling"),
            ("indexer_budget", json!(4096), "indexer_budget"),
            ("ngram_size", json!(4), "ngram_size"),
            ("ple_layer_ids", json!([]), "ple_layer_ids"),
            ("layer_types", json!([]), "layer_types"),
        ];
        for (field, value, refused) in changes {
            let mut text = served();
            assert_eq!(semantics(&text), None);
            text.insert(field.to_string(), value);
            assert_eq!(semantics(&text), Some(refused), "{field}");
        }
    }

    /// Upstream cuda_config_test.zig:511's test.
    #[test]
    fn each_layers_label_is_exactly_the_role_the_kernels_run_a_sliding_or_misspelt_one_is_refused() {
        let full = 3; // the first full-attention layer
        assert!(!linear_layer(full) && linear_layer(0));
        let cases = [
            (full, "sliding_attention"),
            (full, "attention"),
            (full, "Full_Attention"),
            (LAYERS_N as usize - 1, "sliding_attention"),
            (0, "full_attention"),
            (0, "sliding_attention"),
        ];
        for (layer, label) in cases {
            let mut text = served();
            assert_eq!(semantics(&text), None);
            let mut kinds = text
                .get("layer_types")
                .and_then(Value::as_array)
                .cloned()
                .unwrap();
            kinds[layer] = json!(label);
            text.insert("layer_types".to_string(), Value::Array(kinds));
            assert_eq!(semantics(&text), Some("layer_types"), "{layer} {label}");
        }
    }

    /// Upstream cuda_config_test.zig:541's test.
    #[test]
    fn ropes_base_and_type_inside_rope_parameters_and_the_mtp_layers_base_are_checked_too() {
        let cases = [
            (false, "rope_theta", json!(1_000_000), "rope_theta"),
            (
                false,
                "partial_rotary_factor",
                json!(0.5),
                "partial_rotary_factor",
            ),
            (false, "type", json!("yarn"), "rope_parameters.rope_type"),
            (false, "factor", json!(4), "rope_parameters.factor"),
            (true, "rope_theta", json!(5_000_000), "mtp.rope_theta"),
            (true, "layer_types", json!([]), "mtp.layer_types"),
        ];
        for (in_mtp, field, value, refused) in cases {
            let mut text = served();
            if in_mtp {
                let mut mtp = text
                    .get("mtp")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap();
                mtp.insert(field.to_string(), value);
                text.insert("mtp".to_string(), Value::Object(mtp));
            } else {
                let mut params = text
                    .get("rope_parameters")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap();
                params.insert(field.to_string(), value);
                text.insert("rope_parameters".to_string(), Value::Object(params));
            }
            assert_eq!(semantics(&text), Some(refused), "{field}");
        }
    }
}
