//! Official Hy4-flash-FP8 (W8A16) checkpoint tensor map; each projection's
//! format comes from its stored tensors.
//!
//! Port of `zig/src/families/hy4_flash/fp8_weights.zig` (357 lines). The
//! module is named `fp8_map` in Rust because `fp8_weights.rs` already ports
//! the distinct `fp8/weights.zig` lane packer.
//!
//! Labelled adaptations: upstream `Checkpoint` is `core.checkpoint.Checkpoint`;
//! the port uses the same core host type. Upstream's `fp8.read` store trait is
//! inlined as [`fp8_read`] (the core `Store` trait is not implemented for
//! `Checkpoint`), matching its e4m3 weight + bf16 block-scale checks. `Map`
//! owns its layer vector and borrows the checkpoint; no allocator or `deinit`.
//! Unused-tensor naming walks a local read-set because the core checkpoint
//! exposes only the unused count.

use std::cell::RefCell;
use std::collections::HashSet;

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::modelopt;
use tensorfold_core::quant::fp8;
use tensorfold_safetensors::{DType, Tensor};

use crate::config::{self, Attention, FeedForward, Text};
use crate::engram;

pub mod nvfp4 {
    //! Re-export of the NVFP4 map beside the W8A16 map.
    pub use crate::fp8_map_nvfp4::*;
}

pub use crate::fp8_map_nvfp4::Stored;

/// The map's refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnsupportedQuantization,
    UnusedTensors,
    BadArchitecture,
    FormatNotLoaded,
    UnsupportedHy4Quant,
    BadEngramGeometry,
    UnsupportedEngram,
    Overflow,
    UnexpectedCheckpoint,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::UnusedTensors => "UnusedTensors",
            Error::BadArchitecture => "BadArchitecture",
            Error::FormatNotLoaded => "FormatNotLoaded",
            Error::UnsupportedHy4Quant => "UnsupportedHy4Quant",
            Error::BadEngramGeometry => "BadEngramGeometry",
            Error::UnsupportedEngram => "UnsupportedEngram",
            Error::Overflow => "Overflow",
            Error::UnexpectedCheckpoint => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for Error {}

impl From<crate::fp8_map_nvfp4::Error> for Error {
    fn from(e: crate::fp8_map_nvfp4::Error) -> Self {
        match e {
            crate::fp8_map_nvfp4::Error::UnexpectedTensor => Error::UnexpectedTensor,
            crate::fp8_map_nvfp4::Error::UnsupportedQuantization => Error::UnsupportedQuantization,
            crate::fp8_map_nvfp4::Error::UnsupportedHy4Quant => Error::UnsupportedHy4Quant,
            crate::fp8_map_nvfp4::Error::Io => Error::UnexpectedCheckpoint,
        }
    }
}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        match e {
            config::Error::BadEngramGeometry => Error::BadEngramGeometry,
            config::Error::Overflow => Error::Overflow,
            _ => Error::UnexpectedTensor,
        }
    }
}

/// A projection `[n, k]` as stored: bf16 alone, or e4m3 codes with bf16
/// `scale_inv` `[ceil(n/128), ceil(k/128)]`.
///
/// Upstream: `fp8_weights.zig:17  pub const Proj`.
#[derive(Clone, Debug)]
pub enum Proj<'a> {
    Bf16(Tensor<'a>),
    Fp8(fp8::Host<'a>),
}

impl Proj<'_> {
    /// Upstream: `fp8_weights.zig:24  Proj.rows`.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Proj::Bf16(t) => t.shape[0],
            Proj::Fp8(f) => f.weight.shape[0],
        }
    }
}

/// One iHC site: fn `[2*hc, hc*hidden]` fp32, base `[2*hc]` fp32, scale `[2]` fp32.
///
/// Upstream: `fp8_weights.zig:30  pub const Hc`.
#[derive(Clone, Debug)]
pub struct Hc<'a> {
    pub fn_: Tensor<'a>,
    pub base: Tensor<'a>,
    pub scale: Tensor<'a>,
}

/// Upstream: `fp8_weights.zig:32  pub const Indexer`.
#[derive(Clone, Debug)]
pub struct Indexer<'a> {
    pub query: Tensor<'a>,
    pub head_weights: Tensor<'a>,
    pub token_key: Tensor<'a>,
    pub token_key_norm: Tensor<'a>,
    pub values: Tensor<'a>,
    pub gates: Tensor<'a>,
    pub key_norm: Tensor<'a>,
    pub ape: Tensor<'a>,
}

/// Upstream: `fp8_weights.zig:43  pub const Attn`.
#[derive(Clone, Debug)]
pub struct Attn<'a> {
    pub q_a: Tensor<'a>,
    pub q_a_norm: Tensor<'a>,
    pub q_b: Proj<'a>,
    pub kv_a: Tensor<'a>,
    pub kv_a_norm: Tensor<'a>,
    pub kv_b: Tensor<'a>,
    pub gate: Proj<'a>,
    pub o: Proj<'a>,
    pub post_norm: Tensor<'a>,
    pub sinks: Tensor<'a>,
    pub indexer: Option<Indexer<'a>>,
}

/// Upstream: `fp8_weights.zig:57  pub const Dense`.
#[derive(Clone, Debug)]
pub struct Dense<'a> {
    pub gate: Tensor<'a>,
    pub up: Tensor<'a>,
    pub down: Tensor<'a>,
    pub post_norm: Tensor<'a>,
}

/// Upstream: `fp8_weights.zig:59  pub const Moe`.
#[derive(Clone, Debug)]
pub struct Moe<'a> {
    pub router: Tensor<'a>,
    pub bias: Tensor<'a>,
    pub latent_down: Tensor<'a>,
    pub latent_up: Tensor<'a>,
    pub gate_up: Tensor<'a>,
    pub gate_up_s: Tensor<'a>,
    pub down: Tensor<'a>,
    pub down_s: Tensor<'a>,
    pub shared: Dense<'a>,
}

/// Upstream: `fp8_weights.zig:71  pub const Engram`.
#[derive(Clone, Debug)]
pub struct Engram<'a> {
    pub table: Tensor<'a>,
    pub table_scale: Option<Tensor<'a>>,
    pub map: Tensor<'a>,
    pub head_norms: Vec<Tensor<'a>>,
    pub value: Tensor<'a>,
    pub value_bias: Tensor<'a>,
    pub keys: [Tensor<'a>; 4],
    pub key_biases: [Tensor<'a>; 4],
    pub norm_keys: [Tensor<'a>; 4],
    pub norm_queries: [Tensor<'a>; 4],
    pub pre_gamma: Tensor<'a>,
    pub stream_scales: [Tensor<'a>; 4],
}

/// A layer's MLP storage.
///
/// Upstream: `fp8_weights.zig:93  mlp: union(enum)`.
#[derive(Clone, Debug)]
pub enum Mlp<'a> {
    Dense(Dense<'a>),
    Moe(Moe<'a>),
    Dense4(nvfp4::Ffn<'a>),
    Moe4(nvfp4::Moe<'a>),
}

/// Upstream: `fp8_weights.zig:86  pub const Layer`.
#[derive(Clone, Debug)]
pub struct Layer<'a> {
    pub input_norm: Tensor<'a>,
    pub post_attn_norm: Tensor<'a>,
    pub hc_attn: Hc<'a>,
    pub hc_mlp: Hc<'a>,
    pub attn: Attn<'a>,
    pub mlp: Mlp<'a>,
    pub engram: Option<Engram<'a>>,
}

/// The tensors outside the decoder layers; `head` bf16, or an NVFP4 build's
/// fp32 (bf16 values widened).
///
/// Upstream: `fp8_weights.zig:99  pub const Top`.
#[derive(Clone, Debug)]
pub struct Top<'a> {
    pub embed: Tensor<'a>,
    pub norm: Tensor<'a>,
    pub head: Tensor<'a>,
    pub hc_head: Hc<'a>,
}

/// Upstream: `fp8_weights.zig:101  pub const Map`.
#[derive(Clone, Debug)]
pub struct Map<'a> {
    pub top: Top<'a>,
    pub layers: Vec<Layer<'a>>,
}

/// Names this map has read, for unused-tensor naming.
struct Used {
    names: RefCell<HashSet<String>>,
}

impl Used {
    fn new() -> Used {
        Used {
            names: RefCell::new(HashSet::new()),
        }
    }

    fn mark(&self, name: &str) {
        self.names.borrow_mut().insert(name.to_string());
    }

    fn skip(&self, ck: &Checkpoint, prefix: &str) {
        for n in ck.names() {
            if n.starts_with(prefix) {
                self.mark(n);
            }
        }
        ck.skip(prefix);
    }
}

fn get<'a>(ck: &'a Checkpoint, used: &Used, name: &str) -> Result<Tensor<'a>, Error> {
    used.mark(name);
    ck.get(name).map_err(|_| Error::UnexpectedTensor)
}

fn expect<'a>(
    ck: &'a Checkpoint,
    used: &Used,
    name: &str,
    dtype: DType,
    shape: &[usize],
) -> Result<Tensor<'a>, Error> {
    used.mark(name);
    ck.expect(name, dtype, shape)
        .map_err(|_| Error::UnexpectedTensor)
}

/// A refused projection's fp8 read: e4m3 weight `[n, k]` and bf16
/// `scale_inv` `[ceil(n/128), ceil(k/128)]`.
fn fp8_read<'a>(
    ck: &'a Checkpoint,
    used: &Used,
    module: &str,
    n: usize,
    k: usize,
) -> Result<fp8::Host<'a>, Error> {
    let weight = get(ck, used, &format!("{module}.weight"))?;
    if weight.dtype != DType::F8E4M3
        || weight.shape != [n, k]
        || weight.data.len() != n.checked_mul(k).ok_or(Error::Overflow)?
    {
        return Err(Error::UnexpectedTensor);
    }
    let shape = [fp8::blocks(n), fp8::blocks(k)];
    let scale_inv = expect(
        ck,
        used,
        &format!("{module}.weight_scale_inv"),
        DType::BF16,
        &shape,
    )?;
    let elems = shape[0].checked_mul(shape[1]).ok_or(Error::Overflow)?;
    if scale_inv.data.len() != elems * 2 {
        return Err(Error::UnexpectedTensor);
    }
    Ok(fp8::Host { weight, scale_inv })
}

/// Upstream: `fp8_weights.zig:112  const Names`.
struct Names<'a, 'b> {
    ck: &'a Checkpoint,
    used: &'b Used,
    i: usize,
}

impl<'a, 'b> Names<'a, 'b> {
    fn name(&self, suffix: &str) -> String {
        format!("model.layers.{}.{suffix}", self.i)
    }

    fn t(&self, dtype: DType, shape: &[usize], suffix: &str) -> Result<Tensor<'a>, Error> {
        expect(self.ck, self.used, &self.name(suffix), dtype, shape)
    }

    fn bf(&self, shape: &[usize], suffix: &str) -> Result<Tensor<'a>, Error> {
        self.t(DType::BF16, shape, suffix)
    }

    fn f32s(&self, shape: &[usize], suffix: &str) -> Result<Tensor<'a>, Error> {
        self.t(DType::F32, shape, suffix)
    }

    /// An fp32 vector the NVFP4 build may store as bf16 (ModelOpt's export
    /// narrows some); loaders widen it exactly.
    fn f32_or_bf(&self, shape: &[usize], suffix: &str) -> Result<Tensor<'a>, Error> {
        let name = self.name(suffix);
        let stored = get(self.ck, self.used, &name)?;
        self.t(
            if stored.dtype == DType::BF16 {
                DType::BF16
            } else {
                DType::F32
            },
            shape,
            suffix,
        )
    }

    /// Read `module` `[n, k]` in whichever format its tensors store: bf16
    /// alone, or e4m3 with bf16 `scale_inv`.
    fn proj(&self, n: usize, k: usize, module: &str) -> Result<Proj<'a>, Error> {
        let w = get(self.ck, self.used, &self.name(&format!("{module}.weight")))?;
        match w.dtype {
            DType::BF16 => {
                if self
                    .ck
                    .has(&self.name(&format!("{module}.weight_scale_inv")))
                {
                    return Err(Error::UnexpectedTensor);
                }
                Ok(Proj::Bf16(self.bf(&[n, k], &format!("{module}.weight"))?))
            }
            DType::F8E4M3 => {
                let prefix = self.name(module);
                Ok(Proj::Fp8(fp8_read(self.ck, self.used, &prefix, n, k)?))
            }
            _ => Err(Error::UnsupportedQuantization),
        }
    }

    fn hc(&self, text: &Text, site: &str) -> Result<Hc<'a>, Error> {
        let m = text.hc_mult as usize;
        let d = text.hidden_size as usize;
        Ok(Hc {
            fn_: self.f32s(&[2 * m, m * d], &format!("{site}.hc_pre.hc_fn"))?,
            base: self.f32s(&[2 * m], &format!("{site}.hc_pre.hc_base"))?,
            scale: self.f32s(&[2], &format!("{site}.hc_pre.hc_scale"))?,
        })
    }
}

fn attn<'a>(nm: &Names<'a, '_>, text: &Text) -> Result<Attn<'a>, Error> {
    let h = text.head_shape(nm.i as u32);
    let d = text.hidden_size as usize;
    let p = "self_attn.";
    let heads = h.heads as usize;
    let value = h.value as usize;
    let q_lora = text.q_lora_rank as usize;
    let kv_lora = text.kv_lora_rank as usize;
    Ok(Attn {
        q_a: nm.bf(&[q_lora, d], &format!("{p}q_a_proj.weight"))?,
        q_a_norm: nm.bf(&[q_lora], &format!("{p}q_a_layernorm.weight"))?,
        q_b: nm.proj(h.query_rows() as usize, q_lora, &format!("{p}q_b_proj"))?,
        kv_a: nm.bf(
            &[kv_lora + h.rotary as usize, d],
            &format!("{p}kv_a_proj_with_mqa.weight"),
        )?,
        kv_a_norm: nm.bf(&[kv_lora], &format!("{p}kv_a_layernorm.weight"))?,
        kv_b: nm.bf(
            &[h.kv_rows() as usize, kv_lora],
            &format!("{p}kv_b_proj.weight"),
        )?,
        gate: nm.proj(heads * value, d, &format!("{p}linear_gate"))?,
        o: nm.proj(d, heads * value, &format!("{p}o_proj"))?,
        post_norm: nm.bf(&[d], &format!("{p}post_proj_norm.weight"))?,
        sinks: nm.f32s(&[heads], &format!("{p}learnable_sink_param"))?,
        indexer: if text.layer_types[nm.i] == Attention::DeepseekSparseAttention {
            Some(indexer(nm, text)?)
        } else {
            None
        },
    })
}

fn indexer<'a>(nm: &Names<'a, '_>, text: &Text) -> Result<Indexer<'a>, Error> {
    let p = "self_attn.compressed_indexer.";
    let n = text.compressed_indexer_head_dim as usize;
    let d = text.hidden_size as usize;
    let ih = text.compressed_indexer_num_attention_heads as usize;
    let ql = text.q_lora_rank as usize;
    Ok(Indexer {
        query: nm.bf(&[ih * n, ql], &format!("{p}query_projection.weight"))?,
        head_weights: nm.bf(&[ih, d], &format!("{p}head_weight_projection.weight"))?,
        token_key: nm.bf(&[n, d], &format!("{p}token_key_projection.weight"))?,
        token_key_norm: nm.bf(&[n], &format!("{p}token_key_norm.weight"))?,
        values: nm.f32s(&[n, n], &format!("{p}key_value_projection.weight"))?,
        gates: nm.f32s(&[n, n], &format!("{p}key_gate_projection.weight"))?,
        key_norm: nm.f32_or_bf(&[n], &format!("{p}key_norm.weight"))?,
        ape: nm.f32s(
            &[text.compressed_indexer_compress_ratio as usize, n],
            &format!("{p}intra_group_ape"),
        )?,
    })
}

fn moe<'a>(nm: &Names<'a, '_>, text: &Text) -> Result<Moe<'a>, Error> {
    let e = text.n_routed_experts as usize;
    let w = text.moe_intermediate_size as usize;
    let l = text.routed_expert_hidden_size as usize;
    let d = text.hidden_size as usize;
    let shared_w = w * text.n_shared_experts as usize;
    let p = "mlp.";
    Ok(Moe {
        router: nm.bf(&[e, d], &format!("{p}gate.weight"))?,
        bias: nm.f32s(&[e], &format!("{p}gate.e_score_correction_bias"))?,
        latent_down: nm.bf(&[l, d], &format!("{p}routed_expert_down_proj.weight"))?,
        latent_up: nm.bf(&[d, l], &format!("{p}routed_expert_up_proj.weight"))?,
        gate_up: nm.t(
            DType::F8E4M3,
            &[e, 2 * w, l],
            &format!("{p}experts.gate_up_proj"),
        )?,
        gate_up_s: nm.bf(
            &[e, fp8::blocks(2 * w), fp8::blocks(l)],
            &format!("{p}experts.gate_up_proj_scale_inv"),
        )?,
        down: nm.t(DType::F8E4M3, &[e, l, w], &format!("{p}experts.down_proj"))?,
        down_s: nm.bf(
            &[e, fp8::blocks(l), fp8::blocks(w)],
            &format!("{p}experts.down_proj_scale_inv"),
        )?,
        shared: Dense {
            gate: nm.bf(
                &[shared_w, d],
                &format!("{p}shared_experts.gate_proj.weight"),
            )?,
            up: nm.bf(&[shared_w, d], &format!("{p}shared_experts.up_proj.weight"))?,
            down: nm.bf(
                &[d, shared_w],
                &format!("{p}shared_experts.down_proj.weight"),
            )?,
            post_norm: nm.bf(&[d], &format!("{p}combine_output_norm.weight"))?,
        },
    })
}

fn engram_tensors<'a>(
    nm: &Names<'a, '_>,
    text: &Text,
    number: u32,
    stored: Stored,
) -> Result<Engram<'a>, Error> {
    if text.hc_mult != 4 {
        return Err(Error::BadArchitecture);
    }
    let p = "engram_layer.";
    let d = text.hidden_size as usize;
    let head_dim = (text.engram_n_embed_per_ngram / text.engram_n_head_per_ngram) as usize;
    let k = engram::COLUMNS * head_dim;
    let rows = text.engram_rows(number)?;
    let (table, table_scale) = match stored {
        Stored::Fp8 => (
            nm.bf(
                &[rows, head_dim],
                &format!("{p}multi_head_embedding.embedding.weight"),
            )?,
            None,
        ),
        Stored::Nvfp4 => (
            nm.t(
                DType::F8E4M3,
                &[rows, head_dim],
                &format!("{p}multi_head_embedding.embedding.weight"),
            )?,
            Some(nm.bf(
                &[rows],
                &format!("{p}multi_head_embedding.embedding.weight_scale_inv"),
            )?),
        ),
    };
    let mut head_norms = Vec::with_capacity(engram::COLUMNS);
    for h in 0..engram::COLUMNS {
        head_norms.push(nm.bf(&[head_dim], &format!("{p}lookup_per_head_norms.{h}.weight"))?);
    }
    let keys = [
        nm.bf(&[d, k], &format!("{p}key_projs.0.weight"))?,
        nm.bf(&[d, k], &format!("{p}key_projs.1.weight"))?,
        nm.bf(&[d, k], &format!("{p}key_projs.2.weight"))?,
        nm.bf(&[d, k], &format!("{p}key_projs.3.weight"))?,
    ];
    let key_biases = [
        nm.bf(&[d], &format!("{p}key_projs.0.bias"))?,
        nm.bf(&[d], &format!("{p}key_projs.1.bias"))?,
        nm.bf(&[d], &format!("{p}key_projs.2.bias"))?,
        nm.bf(&[d], &format!("{p}key_projs.3.bias"))?,
    ];
    let norm_keys = [
        nm.bf(&[d], &format!("{p}norm_key.0.weight"))?,
        nm.bf(&[d], &format!("{p}norm_key.1.weight"))?,
        nm.bf(&[d], &format!("{p}norm_key.2.weight"))?,
        nm.bf(&[d], &format!("{p}norm_key.3.weight"))?,
    ];
    let norm_queries = [
        nm.bf(&[d], &format!("{p}norm_query.0.weight"))?,
        nm.bf(&[d], &format!("{p}norm_query.1.weight"))?,
        nm.bf(&[d], &format!("{p}norm_query.2.weight"))?,
        nm.bf(&[d], &format!("{p}norm_query.3.weight"))?,
    ];
    let stream_scales = [
        nm.bf(&[d], &format!("{p}unified_per_hc_scales.0"))?,
        nm.bf(&[d], &format!("{p}unified_per_hc_scales.1"))?,
        nm.bf(&[d], &format!("{p}unified_per_hc_scales.2"))?,
        nm.bf(&[d], &format!("{p}unified_per_hc_scales.3"))?,
    ];
    Ok(Engram {
        table,
        table_scale,
        map: nm.t(
            DType::I32,
            &[text.engram_lookup_table_size as usize],
            &format!("{p}lookup_table"),
        )?,
        head_norms,
        value: nm.bf(&[d, k], &format!("{p}value_proj.weight"))?,
        value_bias: nm.bf(&[d], &format!("{p}value_proj.bias"))?,
        keys,
        key_biases,
        norm_keys,
        norm_queries,
        pre_gamma: nm.bf(&[d], &format!("{p}unified_pre_gamma"))?,
        stream_scales,
    })
}

fn mark_nvfp4_proj(used: &Used, module: &str) {
    for tail in ["weight", "weight_scale", "weight_scale_2", "input_scale"] {
        used.mark(&format!("{module}.{tail}"));
    }
}

fn mark_nvfp4_ffn(used: &Used, prefix: &str, norm: &str) {
    for p in ["gate_proj", "up_proj", "down_proj"] {
        mark_nvfp4_proj(used, &format!("{prefix}{p}"));
    }
    used.mark(norm);
}

fn mark_nvfp4_mlp(used: &Used, text: &Text, i: usize) {
    let p = format!("model.layers.{i}.mlp.");
    if text.mlp_layer_types[i] == FeedForward::Dense {
        mark_nvfp4_ffn(used, &p, &format!("{p}post_fc2_norm.weight"));
        return;
    }
    for n in [
        "gate.weight",
        "gate.e_score_correction_bias",
        "routed_expert_down_proj.weight",
        "routed_expert_up_proj.weight",
    ] {
        used.mark(&format!("{p}{n}"));
    }
    for e in 0..text.n_routed_experts as usize {
        for which in ["gate_proj", "up_proj", "down_proj"] {
            mark_nvfp4_proj(used, &format!("{p}experts.{e}.{which}"));
        }
    }
    mark_nvfp4_ffn(
        used,
        &format!("{p}shared_experts."),
        &format!("{p}combine_output_norm.weight"),
    );
}

fn layer_with<'a>(
    ck: &'a Checkpoint,
    used: &Used,
    text: &Text,
    i: usize,
    stored: Stored,
) -> Result<Layer<'a>, Error> {
    let nm = Names { ck, used, i };
    let d = text.hidden_size as usize;
    let one_based = (i + 1) as u32;
    let has_engram = text.engram_layer_ids.contains(&one_based);
    let mlp = if stored == Stored::Nvfp4 {
        let _ = text;
        mark_nvfp4_mlp(used, text, i);
        if text.mlp_layer_types[i] == FeedForward::Dense {
            Mlp::Dense4(nvfp4::dense(ck, text, i)?)
        } else {
            Mlp::Moe4(nvfp4::moe(ck, text, i)?)
        }
    } else if text.mlp_layer_types[i] == FeedForward::Dense {
        Mlp::Dense(Dense {
            gate: nm.bf(
                &[text.intermediate_size as usize, d],
                "mlp.gate_proj.weight",
            )?,
            up: nm.bf(&[text.intermediate_size as usize, d], "mlp.up_proj.weight")?,
            down: nm.bf(
                &[d, text.intermediate_size as usize],
                "mlp.down_proj.weight",
            )?,
            post_norm: nm.bf(&[d], "mlp.post_fc2_norm.weight")?,
        })
    } else {
        Mlp::Moe(moe(&nm, text)?)
    };
    Ok(Layer {
        input_norm: nm.bf(&[d], "input_layernorm.weight")?,
        post_attn_norm: nm.bf(&[d], "post_attention_layernorm.weight")?,
        hc_attn: nm.hc(text, "hc_attn_layer")?,
        hc_mlp: nm.hc(text, "hc_mlp_layer")?,
        attn: attn(&nm, text)?,
        mlp,
        engram: if has_engram {
            Some(engram_tensors(&nm, text, one_based, stored)?)
        } else {
            None
        },
    })
}

/// Read zero-based layer `i`'s W8A16 checkpoint tensors.
///
/// Upstream: `fp8_weights.zig:257  pub fn layer`.
///
/// # Errors
/// The map's refusals.
pub fn layer<'a>(ck: &'a Checkpoint, text: &Text, i: usize) -> Result<Layer<'a>, Error> {
    layer_as(ck, text, i, Stored::Fp8)
}

/// Read zero-based layer `i`'s tensors as `stored` keeps them.
///
/// Upstream: `fp8_weights.zig:262  pub fn layerAs`.
///
/// # Errors
/// The map's refusals.
pub fn layer_as<'a>(
    ck: &'a Checkpoint,
    text: &Text,
    i: usize,
    stored: Stored,
) -> Result<Layer<'a>, Error> {
    let used = Used::new();
    layer_with(ck, &used, text, i, stored)
}

fn top_with<'a>(
    ck: &'a Checkpoint,
    used: &Used,
    text: &Text,
    stored: Stored,
) -> Result<Top<'a>, Error> {
    let m = text.hc_mult as usize;
    let d = text.hidden_size as usize;
    let vocab = text.vocab_size as usize;
    Ok(Top {
        embed: expect(
            ck,
            used,
            "model.embed_tokens.weight",
            DType::BF16,
            &[vocab, d],
        )?,
        norm: expect(ck, used, "model.norm.weight", DType::BF16, &[d])?,
        head: expect(
            ck,
            used,
            "lm_head.weight",
            if stored == Stored::Nvfp4 {
                DType::F32
            } else {
                DType::BF16
            },
            &[vocab, d],
        )?,
        hc_head: Hc {
            fn_: expect(
                ck,
                used,
                "model.hc_head.hc_head_fn",
                DType::F32,
                &[m, m * d],
            )?,
            base: expect(ck, used, "model.hc_head.hc_head_base", DType::F32, &[m])?,
            scale: expect(ck, used, "model.hc_head.hc_head_scale", DType::F32, &[1])?,
        },
    })
}

/// Read the top-level embeddings, final norm, lm_head, and hc_head tensors.
///
/// Upstream: `fp8_weights.zig:287  pub fn top`.
///
/// # Errors
/// The map's refusals.
pub fn top<'a>(ck: &'a Checkpoint, text: &Text) -> Result<Top<'a>, Error> {
    top_as(ck, text, Stored::Fp8)
}

/// [`top`] for a `stored` build.
///
/// Upstream: `fp8_weights.zig:292  pub fn topAs`.
///
/// # Errors
/// The map's refusals.
pub fn top_as<'a>(ck: &'a Checkpoint, text: &Text, stored: Stored) -> Result<Top<'a>, Error> {
    let used = Used::new();
    top_with(ck, &used, text, stored)
}

/// The first MoE layer's routed experts name the build's storage.
///
/// Upstream: `fp8_weights.zig:308  pub fn checkStored`.
///
/// # Errors
/// [`Error::UnsupportedQuantization`] when the named tensors are absent.
pub fn check_stored(ck: &Checkpoint, text: &Text, stored: Stored) -> Result<(), Error> {
    let Some(first) = text
        .mlp_layer_types
        .iter()
        .position(|&k| k == FeedForward::Sparse)
    else {
        return Ok(());
    };
    let name = match stored {
        Stored::Fp8 => format!("model.layers.{first}.mlp.experts.gate_up_proj"),
        Stored::Nvfp4 => format!("model.layers.{first}.mlp.experts.0.gate_proj.weight"),
    };
    if !ck.has(&name) {
        return Err(Error::UnsupportedQuantization);
    }
    Ok(())
}

/// The build's MLP storage, its kernels loaded with `AllKernels` (`fp4_loaded`)
/// and its tensors where the file says.
///
/// Upstream: `fp8_weights.zig:319  pub fn storedFor`.
///
/// # Errors
/// [`Stored::read`]'s refusals, [`Error::FormatNotLoaded`] for NVFP4 without
/// the FP4 kernels, or [`check_stored`]'s.
pub fn stored_for(
    dir: &std::path::Path,
    ck: &Checkpoint,
    text: &Text,
    fp4_loaded: bool,
) -> Result<Stored, Error> {
    let stored = Stored::read(dir)?;
    if stored == Stored::Nvfp4 && !fp4_loaded {
        return Err(Error::FormatNotLoaded);
    }
    check_stored(ck, text, stored)?;
    Ok(stored)
}

fn mapped_with<'a>(
    ck: &'a Checkpoint,
    used: &Used,
    text: &Text,
    stored: Stored,
) -> Result<Map<'a>, Error> {
    check_stored(ck, text, stored)?;
    let top = top_with(ck, used, text, stored)?;
    let mut layers = Vec::with_capacity(text.num_hidden_layers as usize);
    for i in 0..text.num_hidden_layers as usize {
        layers.push(layer_with(ck, used, text, i, stored)?);
    }
    used.skip(ck, "model.dfly_layers.");
    used.skip(ck, "vit.");
    Ok(Map { top, layers })
}

/// Map every backbone tensor and mark DFly2 and vision prefixes as skipped on
/// purpose.
///
/// Upstream: `fp8_weights.zig:327  pub fn mapped`.
///
/// # Errors
/// The map's refusals.
pub fn mapped<'a>(ck: &'a Checkpoint, text: &Text) -> Result<Map<'a>, Error> {
    mapped_as(ck, text, Stored::Fp8)
}

/// [`mapped`] for a `stored` build.
///
/// Upstream: `fp8_weights.zig:332  pub fn mappedAs`.
///
/// # Errors
/// The map's refusals.
pub fn mapped_as<'a>(ck: &'a Checkpoint, text: &Text, stored: Stored) -> Result<Map<'a>, Error> {
    let used = Used::new();
    mapped_with(ck, &used, text, stored)
}

/// Map the W8A16 backbone and refuse any unmapped checkpoint tensor, naming
/// it in `why` when given.
///
/// Upstream: `fp8_weights.zig:343  pub fn map`.
///
/// # Errors
/// The map's refusals or [`Error::UnusedTensors`].
pub fn map<'a>(
    ck: &'a Checkpoint,
    text: &Text,
    why: Option<&mut modelopt::Why>,
) -> Result<Map<'a>, Error> {
    map_as(ck, text, Stored::Fp8, why)
}

/// [`map`] for a `stored` build.
///
/// Upstream: `fp8_weights.zig:348  pub fn mapAs`.
///
/// # Errors
/// The map's refusals or [`Error::UnusedTensors`].
pub fn map_as<'a>(
    ck: &'a Checkpoint,
    text: &Text,
    stored: Stored,
    why: Option<&mut modelopt::Why>,
) -> Result<Map<'a>, Error> {
    let used = Used::new();
    let m = mapped_with(ck, &used, text, stored)?;
    if let Some(w) = why {
        let seen = used.names.borrow();
        for key in ck.names() {
            if !seen.contains(key) {
                w.set(format!("unused checkpoint tensor {key}"));
                return Err(Error::UnusedTensors);
            }
        }
    }
    if ck.unused() != 0 {
        return Err(Error::UnusedTensors);
    }
    Ok(m)
}
