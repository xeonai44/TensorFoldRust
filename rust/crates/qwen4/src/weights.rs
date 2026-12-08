//! Shape and format ownership for dense Qwen4. Readers retain the
//! checkpoint's codes and scales.
//!
//! Port of `zig/src/families/qwen4/weights.zig` (331 lines): the tensor
//! census a checkpoint must hold (the walk over the config's layers), the
//! header admission (dtype and shape per role), and the quant-block
//! validation against the loaded projections.

use crate::config::Config;
use crate::fields::{Problem, UnsupportedQwen4};
use crate::moe_quant::{self, MoeError};
use tensorfold_flashnext::ngram_geometry::{self, NgramError};
use crate::quant::Recipe;
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::safetensors::Entry;

/// The combined refusals: the named problem, the MoE files', the n-gram geometry.
#[derive(Debug)]
pub enum WeightsError {
    Unsupported,
    Moe(MoeError),
    Ngram(NgramError),
}

impl std::fmt::Display for WeightsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightsError::Unsupported => f.write_str("UnsupportedQwen4"),
            WeightsError::Moe(e) => write!(f, "{e}"),
            WeightsError::Ngram(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for WeightsError {}

impl From<UnsupportedQwen4> for WeightsError {
    fn from(_: UnsupportedQwen4) -> Self {
        WeightsError::Unsupported
    }
}

impl From<MoeError> for WeightsError {
    fn from(e: MoeError) -> Self {
        WeightsError::Moe(e)
    }
}

impl From<NgramError> for WeightsError {
    fn from(e: NgramError) -> Self {
        WeightsError::Ngram(e)
    }
}

/// The checkpoint's tensor-name namespace (upstream weights.zig:7
/// Namespace).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Namespace {
    Causal,
    Conditional,
    Mlx,
}

impl Namespace {
    pub fn prefix(self) -> &'static str {
        match self {
            Namespace::Causal => "model.",
            Namespace::Conditional => "model.language_model.",
            Namespace::Mlx => "language_model.model.",
        }
    }
}

/// A tensor's rank and up to three dimensions (upstream weights.zig:19
/// Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rank: u8,
    pub dims: [usize; 3],
}

impl Shape {
    fn of(dims: &[usize]) -> Shape {
        let mut shape = Shape {
            rank: dims.len() as u8,
            dims: [1; 3],
        };
        shape.dims[..dims.len()].copy_from_slice(dims);
        shape
    }

    fn as_slice(&self) -> &[usize] {
        &self.dims[..self.rank as usize]
    }
}

/// What a tensor is for (upstream weights.zig:20 Role).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Matrix,
    Norm,
    Conv,
    ScalarVector,
    Embedding,
    IntegerVector,
    Fp8Table,
    Bf16Table,
    TableScale,
    ExpertStack,
}

/// The packed PLE table's storage (upstream weights.zig:21 PackedPle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PackedPle {
    #[default]
    ScaledFp8,
    Bf16,
}

/// The shared expert's storage (upstream weights.zig:22 SharedExpert).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SharedExpert {
    #[default]
    Safetensors,
    Tfp6,
}

/// One required tensor (upstream weights.zig:23 Want).
#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub role: Role,
    pub shape: Shape,
    pub recipe: Recipe,
}

/// What the admission counted (upstream weights.zig:24 Stats).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub tensors: usize,
    pub matrices: usize,
    pub packed_ple: PackedPle,
    pub shared_expert: SharedExpert,
}

/// The walk's receiver: `take(name, want)` for every required stem
/// (upstream's `sink.take`).
pub trait Sink {
    fn take(&mut self, name: &str, want: Want, p: &mut Problem) -> Result<(), WeightsError>;
}

/// Walk the required tensor stems in the default packed layout (upstream
/// weights.zig:27 walk).
pub fn walk<S: Sink>(
    c: &Config,
    ns: Namespace,
    sink: &mut S,
    p: &mut Problem,
) -> Result<(), WeightsError> {
    walk_packed(c, ns, PackedPle::ScaledFp8, sink, p)
}

pub fn walk_packed<S: Sink>(
    c: &Config,
    ns: Namespace,
    packed_ple: PackedPle,
    sink: &mut S,
    p: &mut Problem,
) -> Result<(), WeightsError> {
    walk_layout(c, ns, packed_ple, SharedExpert::Safetensors, sink, p)
}

/// The full walk with the PLE and shared-expert storage choices (upstream
/// weights.zig:34 walkLayout).
pub fn walk_layout<S: Sink>(
    c: &Config,
    ns: Namespace,
    packed_ple: PackedPle,
    shared_expert: SharedExpert,
    sink: &mut S,
    p: &mut Problem,
) -> Result<(), WeightsError> {
    if shared_expert == SharedExpert::Tfp6 && c.experts == 0 {
        return Err(p.reject("TFP6 shared expert requires routed layers").into());
    }
    let mut w = Walker {
        c,
        sink,
        p,
        packed_ple,
        ple_ordinal: 0,
    };
    let pre = ns.prefix();
    w.matrix(&format!("{pre}embed_tokens"), c.vocab, c.hidden, Role::Embedding)?;
    if !c.tie_embeddings {
        w.matrix(
            if ns == Namespace::Mlx {
                "language_model.lm_head"
            } else {
                "lm_head"
            },
            c.vocab,
            c.hidden,
            Role::Matrix,
        )?;
    }
    w.hc(&format!("{pre}hyper_connection_mixer"), false)?;
    // The supplied model has a final grouped HC norm in the mixer, no
    // separate transformer RMSNorm.
    for i in 0..c.layers {
        let layer = format!("{pre}layers.{i}");
        for part in ["attn_hyper_connection", "mlp_hyper_connection"] {
            w.hc(&format!("{layer}.{part}"), true)?;
        }
        if c.experts > 0 {
            w.proj(&layer, "mlp.gate", c.experts, c.hidden)?;
            w.proj(&layer, "mlp.shared_expert_gate", 1, c.hidden)?;
            if shared_expert == SharedExpert::Safetensors {
                w.shared(&layer)?;
            }
        } else {
            w.proj(&layer, "mlp.gate_proj", c.intermediate, c.hidden)?;
            w.proj(&layer, "mlp.up_proj", c.intermediate, c.hidden)?;
            w.proj(&layer, "mlp.down_proj", c.hidden, c.intermediate)?;
        }
        match c.kinds[i] {
            crate::config::Kind::LinearAttention => {
                w.proj(&layer, "linear_attn.in_proj_qkv", c.conv_width(), c.hidden)?;
                w.proj(&layer, "linear_attn.in_proj_z", c.value_width(), c.hidden)?;
                w.proj(&layer, "linear_attn.in_proj_b", c.value_heads, c.hidden)?;
                w.proj(&layer, "linear_attn.in_proj_a", c.value_heads, c.hidden)?;
                w.proj(&layer, "linear_attn.out_proj", c.hidden, c.value_width())?;
                w.raw(
                    &layer,
                    "linear_attn.conv1d.weight",
                    Role::Conv,
                    &[c.conv_width(), 1, c.conv],
                )?;
                w.raw(
                    &layer,
                    "linear_attn.A_log",
                    Role::ScalarVector,
                    &[c.value_heads],
                )?;
                w.raw(
                    &layer,
                    "linear_attn.dt_bias",
                    Role::ScalarVector,
                    &[c.value_heads],
                )?;
                w.raw(
                    &layer,
                    "linear_attn.norm.weight",
                    Role::Norm,
                    &[c.value_dim],
                )?;
            }
            crate::config::Kind::IndexedAttention => w.indexed(&layer)?,
        }
        if c.ple[i] {
            w.ple(&layer)?;
            w.ple_ordinal += 1;
        }
    }
    Ok(())
}

/// The MTP head's bare `mtp.` tensors, walked only by the drafter's loader;
/// plain decoding never reads them (upstream weights.zig:78 walkMtp).
pub fn walk_mtp<S: Sink>(
    c: &Config,
    sink: &mut S,
    p: &mut Problem,
) -> Result<(), WeightsError> {
    if c.experts == 0 {
        return Err(p.reject("mtp").into());
    }
    let mut w = Walker {
        c,
        sink,
        p,
        packed_ple: PackedPle::ScaledFp8,
        ple_ordinal: 0,
    };
    w.proj("mtp", "fc_embedding", c.hidden, c.hidden)?;
    w.proj("mtp", "fc_hidden", c.hidden, c.hidden)?;
    w.raw("mtp", "pre_fc_norm_embedding.weight", Role::Norm, &[c.hidden])?;
    w.raw("mtp", "pre_fc_norm_hidden.weight", Role::Norm, &[c.wide()])?;
    w.hc("mtp.hyper_connection_mixer", false)?;
    let layer = "mtp.layers.0";
    w.hc(&format!("{layer}.attn_hyper_connection"), true)?;
    w.hc(&format!("{layer}.mlp_hyper_connection"), true)?;
    w.indexed(layer)?;
    w.proj(layer, "mlp.gate", c.experts, c.hidden)?;
    w.proj(layer, "mlp.shared_expert_gate", 1, c.hidden)?;
    w.shared(layer)?;
    // Fused per-expert stacks: rows [0, I) of gate_up are an expert's gate,
    // [I, 2I) its up projection.
    w.raw(
        layer,
        "mlp.experts.gate_up_proj",
        Role::ExpertStack,
        &[c.experts, 2 * c.intermediate, c.hidden],
    )?;
    w.raw(
        layer,
        "mlp.experts.down_proj",
        Role::ExpertStack,
        &[c.experts, c.hidden, c.intermediate],
    )?;
    Ok(())
}

/// The MTP head's headers in their stored formats; the first missing or
/// different tensor names itself (upstream weights.zig:98 admitMtp).
pub fn admit_mtp(
    c: &Config,
    map: &Header,
    p: &mut Problem,
) -> Result<(), WeightsError> {
    let mut sink = HeaderSink::new(map);
    walk_mtp(c, &mut sink, p)
}

/// The walk's state over one sink (upstream weights.zig:104 Walker).
struct Walker<'a, S: Sink> {
    c: &'a Config,
    sink: &'a mut S,
    p: &'a mut Problem,
    packed_ple: PackedPle,
    ple_ordinal: usize,
}

impl<S: Sink> Walker<'_, S> {
    fn matrix(
        &mut self,
        name: &str,
        n: usize,
        k: usize,
        role: Role,
    ) -> Result<(), WeightsError> {
        let recipe = self.c.quant.of(name, self.p)?;
        self.sink.take(
            name,
            Want {
                role,
                shape: Shape {
                    rank: 2,
                    dims: [n, k, 1],
                },
                recipe,
            },
            self.p,
        )
    }

    fn proj(&mut self, stem: &str, tail: &str, n: usize, k: usize) -> Result<(), WeightsError> {
        self.matrix(&format!("{stem}.{tail}"), n, k, Role::Matrix)
    }

    fn raw(
        &mut self,
        stem: &str,
        tail: &str,
        role: Role,
        dims: &[usize],
    ) -> Result<(), WeightsError> {
        self.sink.take(
            &format!("{stem}.{tail}"),
            Want {
                role,
                shape: Shape::of(dims),
                recipe: Recipe::default(),
            },
            self.p,
        )
    }

    fn indexed(&mut self, layer: &str) -> Result<(), WeightsError> {
        let c = self.c;
        self.proj(layer, "self_attn.q_proj", 2 * c.heads * c.head_dim, c.hidden)?;
        self.proj(layer, "self_attn.k_proj", c.kv_heads * c.head_dim, c.hidden)?;
        self.proj(layer, "self_attn.v_proj", c.kv_heads * c.head_dim, c.hidden)?;
        self.proj(layer, "self_attn.o_proj", c.hidden, c.heads * c.head_dim)?;
        self.proj(
            layer,
            "self_attn.indexer.index_qk_proj",
            (c.index_heads + 1) * c.index_dim,
            c.hidden,
        )?;
        for name in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
            self.raw(layer, name, Role::Norm, &[c.head_dim])?;
        }
        for name in [
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight",
        ] {
            self.raw(layer, name, Role::Norm, &[c.index_dim])?;
        }
        Ok(())
    }

    fn shared(&mut self, layer: &str) -> Result<(), WeightsError> {
        let c = self.c;
        self.proj(layer, "mlp.shared_expert.gate_proj", c.intermediate, c.hidden)?;
        self.proj(layer, "mlp.shared_expert.up_proj", c.intermediate, c.hidden)?;
        self.proj(layer, "mlp.shared_expert.down_proj", c.hidden, c.intermediate)?;
        Ok(())
    }

    fn hc(&mut self, stem: &str, inject: bool) -> Result<(), WeightsError> {
        let c = self.c;
        self.raw(stem, "hc_norm.weight", Role::Norm, &[c.wide()])?;
        self.proj(stem, "input_mix_weight_down", c.lowrank, c.wide())?;
        self.proj(stem, "input_mix_weight_up", c.wide(), c.lowrank)?;
        if inject {
            self.proj(stem, "block_inject_weight", c.streams, c.wide())?;
        }
        Ok(())
    }

    fn ple(&mut self, stem: &str) -> Result<(), WeightsError> {
        let c = self.c;
        let pre = format!("{stem}.ple");
        self.proj(&pre, "key_proj", c.wide(), c.ple_dim)?;
        self.proj(&pre, "value_proj", c.hidden, c.ple_dim)?;
        for name in ["norm_key.weight", "norm_query.weight", "norm_conv.weight"] {
            self.raw(&pre, name, Role::Norm, &[c.wide()])?;
        }
        self.raw(&pre, "conv1d.weight", Role::Conv, &[c.wide(), 1, c.ple_conv])?;
        let heads = (c.ngram - 1) * c.ngram_heads;
        self.raw(
            &pre,
            "ple_embedding.layer_multipliers",
            Role::IntegerVector,
            &[c.ngram],
        )?;
        self.raw(
            &pre,
            "ple_embedding.ngram_heads_vocab_sizes",
            Role::IntegerVector,
            &[heads],
        )?;
        self.raw(
            &pre,
            "ple_embedding.ngram_heads_offsets",
            Role::IntegerVector,
            &[heads],
        )?;
        let rows = ngram_geometry::table_rows(
            c.ngram_vocab,
            heads,
            self.ple_ordinal,
            c.ngram_divisor,
        )?;
        if c.experts > 0 {
            let shard_rows = packed_shard_rows(rows, c.ngram_parts, self.p)?;
            let storage: Role = if self.packed_ple == PackedPle::Bf16 {
                Role::Bf16Table
            } else {
                Role::Fp8Table
            };
            for i in 0..c.ngram_parts {
                self.raw(
                    &pre,
                    &format!("ple_embedding.ngram_embedding.shard_{i}.weight"),
                    storage,
                    &[shard_rows, c.ple_dim / heads],
                )?;
            }
            if self.packed_ple == PackedPle::ScaledFp8 {
                self.raw(
                    &pre,
                    "ple_embedding.ngram_embedding.weight_scale",
                    Role::TableScale,
                    &[1],
                )?;
            }
            return Ok(());
        }
        self.matrix(
            &format!("{stem}.ple.ple_embedding.ngram_embedding"),
            rows,
            c.ple_dim / heads,
            Role::Embedding,
        )
    }
}

/// The rows a packed PLE shard holds (upstream weights.zig:180
/// packedShardRows): a positive, even split.
pub fn packed_shard_rows(rows: usize, parts: usize, p: &mut Problem) -> Result<usize, WeightsError> {
    if parts == 0 || rows < parts || rows % parts != 0 {
        return Err(p.reject("split_ngram_parts").into());
    }
    Ok(rows / parts)
}

/// An ordered, name-keyed header view (the port's shape for upstream's
/// `st.Header` map, built from the safetensors entries).
#[derive(Debug, Default)]
pub struct Header {
    entries: Vec<(String, Entry)>,
}

impl Header {
    pub fn new(entries: Vec<(String, Entry)>) -> Header {
        Header { entries }
    }

    pub fn get(&self, name: &str) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, e)| e)
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.entries.iter().position(|(k, _)| k == name)
    }

    pub fn key(&self, index: usize) -> &str {
        &self.entries[index].0
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index_of(name).is_some()
    }
}

/// Whether the entry is `dtype` with exactly `dims` and a byte span the
/// element count fills (upstream weights.zig:194 same).
fn same(e: &Entry, dtype: DType, dims: &[usize]) -> bool {
    if e.dtype != dtype || e.shape.len() != dims.len() {
        return false;
    }
    for (d, i) in dims.iter().zip(&e.shape) {
        if i != d {
            return false;
        }
    }
    let mut bytes = dtype.size();
    for d in dims {
        let Some(next) = bytes.checked_mul(*d) else {
            return false;
        };
        bytes = next;
    }
    e.end >= e.start && e.end - e.start == bytes
}

/// Validate the stored headers of one tensor, by role and recipe
/// (upstream weights.zig:204 headers). Does not dequantize, reinterpret,
/// transpose or change the checkpoint.
pub fn headers(
    name: &str,
    w: Want,
    map: &Header,
    p: &mut Problem,
) -> Result<(), WeightsError> {
    if w.role != Role::Matrix && w.role != Role::Embedding {
        let Some(e) = map.get(name) else {
            return Err(p.reject(name).into());
        };
        // The drafter runs each expert's slices in the stored BF16; other
        // expert encodings are refused, not converted.
        if w.role == Role::ExpertStack {
            return if same(e, DType::BF16, w.shape.as_slice()) {
                Ok(())
            } else {
                Err(p.reject(name).into())
            };
        }
        if w.role == Role::Fp8Table || w.role == Role::Bf16Table || w.role == Role::TableScale {
            let want = if w.role == Role::Fp8Table {
                DType::F8E4M3
            } else {
                DType::BF16
            };
            if !same(e, want, w.shape.as_slice()) {
                if w.role != Role::TableScale {
                    return Err(WeightsError::Moe(moe_quant::file_error(
                        p,
                        name,
                        MoeError::Other("Qwen4MoeTableShardShape".into()),
                    )));
                }
                return Err(p.reject(name).into());
            }
        } else if w.role == Role::IntegerVector {
            if !same(e, DType::I64, w.shape.as_slice()) {
                return Err(p.reject(name).into());
            }
        } else if !same(e, DType::BF16, w.shape.as_slice())
            && !same(e, DType::F32, w.shape.as_slice())
        {
            return Err(p.reject(name).into());
        }
        return Ok(());
    }
    let n = w.shape.dims[0];
    let k = w.shape.dims[1];
    let weight = format!("{name}.weight");
    let Some(e) = map.get(&weight) else {
        return Err(p.reject(&weight).into());
    };
    match w.recipe.format {
        crate::quant::Format::Bf16 => {
            if !same(e, DType::BF16, &[n, k]) {
                return Err(p.reject(&weight).into());
            }
        }
        crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8 => {
            let bits: usize = if w.recipe.format == crate::quant::Format::Mlx4 {
                4
            } else {
                8
            };
            let g = w.recipe.group;
            if g == 0 || k % g != 0 || k % (32 / bits) != 0 || !same(e, DType::U32, &[n, k / (32 / bits)])
            {
                return Err(p.reject(&weight).into());
            }
            let scale_name = format!("{name}.scales");
            let Some(s) = map.get(&scale_name) else {
                return Err(p.reject(&scale_name).into());
            };
            let bias_name = format!("{name}.biases");
            let Some(bias) = map.get(&bias_name) else {
                return Err(p.reject(name).into());
            };
            if !matches!(s.dtype, DType::BF16 | DType::F16 | DType::F32)
                || !same(s, s.dtype, &[n, k / g])
                || !same(bias, s.dtype, &[n, k / g])
            {
                return Err(p.reject(name).into());
            }
        }
        crate::quant::Format::Fp8 => {
            if !same(e, DType::F8E4M3, &[n, k]) {
                return Err(p.reject(&weight).into());
            }
            scalar(map, &format!("{name}.weight_scale"), p)?;
        }
        crate::quant::Format::Nvfp4 => {
            if k % 16 != 0 || !same(e, DType::U8, &[n, k / 2]) {
                return Err(p.reject(&weight).into());
            }
            let scale_name = format!("{name}.weight_scale");
            let Some(scale) = map.get(&scale_name) else {
                return Err(p.reject(&scale_name).into());
            };
            if !same(scale, DType::F8E4M3, &[n, k / 16]) {
                return Err(p.reject(&scale_name).into());
            }
            scalar(map, &format!("{name}.weight_scale_2"), p)?;
        }
    }
    Ok(())
}

fn scalar(map: &Header, name: &str, p: &mut Problem) -> Result<(), WeightsError> {
    let Some(e) = map.get(name) else {
        return Err(p.reject(name).into());
    };
    if !same(e, DType::F32, &[]) && !same(e, DType::F32, &[1]) {
        return Err(p.reject(name).into());
    }
    Ok(())
}

/// Every header must have a role. A partial load cannot silently omit
/// another projection or head (upstream weights.zig:255 admit).
pub fn admit(
    c: &Config,
    ns: Namespace,
    map: &Header,
    p: &mut Problem,
) -> Result<Stats, WeightsError> {
    admit_layout(c, ns, map, SharedExpert::Safetensors, p)
}

pub fn admit_layout(
    c: &Config,
    ns: Namespace,
    map: &Header,
    shared_expert: SharedExpert,
    p: &mut Problem,
) -> Result<Stats, WeightsError> {
    let packed_ple = packed_ple_of(c, ns, map, p)?;
    let mut sink = HeaderSink::new(map);
    sink.stats = Stats {
        packed_ple,
        shared_expert,
        ..Stats::default()
    };
    walk_layout(c, ns, packed_ple, shared_expert, &mut sink, p)?;
    let projections: Vec<String> = sink.projections.iter().cloned().collect();
    c.quant.validate_used(&projections, p)?;
    for name in map.keys() {
        if !sink.used.contains(name) && !unread(c, ns, name) {
            return Err(p.reject(name).into());
        }
    }
    Ok(sink.stats)
}

fn packed_ple_of(
    c: &Config,
    ns: Namespace,
    map: &Header,
    p: &mut Problem,
) -> Result<PackedPle, WeightsError> {
    if c.experts == 0 {
        return Ok(PackedPle::ScaledFp8);
    }
    let mut found: Option<PackedPle> = None;
    for (layer, enabled) in c.ple[..c.layers].iter().enumerate() {
        if !enabled {
            continue;
        }
        let name = format!(
            "{}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight",
            ns.prefix()
        );
        let Some(e) = map.get(&name) else {
            return Err(p.reject(&name).into());
        };
        let packed_ple = match e.dtype {
            DType::BF16 => PackedPle::Bf16,
            DType::F8E4M3 => PackedPle::ScaledFp8,
            _ => return Err(p.reject(&name).into()),
        };
        if let Some(previous) = found {
            if packed_ple != previous {
                return Err(p.reject(&name).into());
            }
        }
        found = Some(packed_ple);
    }
    Ok(found.unwrap_or(PackedPle::ScaledFp8))
}

/// What the reference text model never reads: the vision tower beside it
/// and the MTP draft layers (upstream weights.zig:288 unread).
fn unread(c: &Config, ns: Namespace, name: &str) -> bool {
    if c.vision && ns == Namespace::Conditional && name.starts_with("model.visual.") {
        return true;
    }
    c.mtp_layers > 0 && name.starts_with("mtp.")
}

/// The admission's sink: marks every used key once, counts, and records the
/// quantized projections (upstream weights.zig:292 HeaderSink; its key
/// identity is kept as owned copies of the header's names).
struct HeaderSink<'a> {
    map: &'a Header,
    used: std::collections::HashSet<String>,
    projections: std::collections::HashSet<String>,
    stats: Stats,
}

impl<'a> HeaderSink<'a> {
    fn new(map: &'a Header) -> HeaderSink<'a> {
        HeaderSink {
            map,
            used: std::collections::HashSet::new(),
            projections: std::collections::HashSet::new(),
            stats: Stats::default(),
        }
    }

    fn mark(&mut self, name: &str, p: &mut Problem) -> Result<(), WeightsError> {
        // Keys live in the validated header, never in the walker's reused
        // name buffer.
        let Some(i) = self.map.index_of(name) else {
            return Err(p.reject(name).into());
        };
        let key = self.map.key(i).to_string();
        if !self.used.insert(key) {
            return Err(p.reject(name).into());
        }
        self.stats.tensors += 1;
        Ok(())
    }
}

impl Sink for HeaderSink<'_> {
    fn take(&mut self, name: &str, w: Want, p: &mut Problem) -> Result<(), WeightsError> {
        // the map is a shared borrow; the problem is the caller's own
        let map = self.map;
        headers(name, w, map, p)?;
        if w.role != Role::Matrix && w.role != Role::Embedding {
            return self.mark(name, p);
        }
        self.stats.matrices += 1;
        let weight = format!("{name}.weight");
        let index = self.map.index_of(&weight).expect("headers admitted it");
        let stored = self.map.key(index).to_string();
        self.projections.insert(stored[..stored.len() - 7].to_string());
        let tails: &[&str] = match w.recipe.format {
            crate::quant::Format::Bf16 => &["weight"],
            crate::quant::Format::Mlx4 | crate::quant::Format::Mlx8 => {
                &["weight", "scales", "biases"]
            }
            crate::quant::Format::Fp8 => &["weight", "weight_scale"],
            crate::quant::Format::Nvfp4 => &["weight", "weight_scale", "weight_scale_2"],
        };
        for tail in tails {
            self.mark(&format!("{name}.{tail}"), p)?;
        }
        // ModelOpt calibration can accompany A16 weights; it never enables
        // activation quantization.
        if w.recipe.format == crate::quant::Format::Fp8
            || w.recipe.format == crate::quant::Format::Nvfp4
        {
            for tail in ["input_scale", "input_scale_2"] {
                let calibration = format!("{name}.{tail}");
                if map.contains(&calibration) {
                    scalar(map, &calibration, p)?;
                    self.mark(&calibration, p)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_ple_shard_division_rejects_zero_oversized_and_uneven_partitions() {
        // upstream weights.zig:185's test
        let mut p = Problem::new();
        for parts in [0usize, 3, 9] {
            assert!(matches!(
                packed_shard_rows(8, parts, &mut p),
                Err(WeightsError::Unsupported)
            ));
            assert_eq!(p.name(), "split_ngram_parts");
        }
        assert!(matches!(packed_shard_rows(8, 2, &mut p), Ok(4)));
    }
}
