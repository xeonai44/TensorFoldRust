//! The Metal graph borrows native scalar tensors and owns only
//! byte-preserving affine layouts.
//!
//! Port of `zig/src/families/qwen27/gpu_weights.zig` (135 lines) — the
//! Metal graph over the checkpoint_metal reader: the NT32 packing walks
//! (the tensor-unit path and the no-tensor-unit rows path), the per-layer
//! lanes, and the lane order on tensor units.

#![cfg(target_os = "macos")]

use tensorfold_core::checkpoint_metal::{Checkpoint, Tensor};
use tensorfold_metal::{Buffer, Device, MTLResourceOptions};
use tensorfold_safetensors::DType;

use crate::config::{Config, Kind};
use crate::projection;
use tensorfold_core::lane_projection as lane;
pub use tensorfold_core::row_projection as row;

/// One quantized triple's tensors (upstream projection.zig:7  Triple).
#[derive(Clone)]
pub struct Triple {
    pub weight: Tensor,
    pub scales: Tensor,
    pub biases: Tensor,
}

/// A layer's mixer by kind (upstream gpu_weights.zig's inline union).
pub enum Mixer {
    Linear(Gdn),
    Attention(Attention),
}

/// Why a Metal weight refused (upstream gpu_weights.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    MissingTextNamespace,
    AmbiguousTextNamespace,
    BadNativeTensor,
    BadProjectionShape,
    BadAffineMetadata,
    MissingTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::MissingTextNamespace => "the checkpoint has no text namespace",
            Error::AmbiguousTextNamespace => "two text namespaces are present",
            Error::BadNativeTensor => "the native tensor's metadata is wrong",
            Error::BadProjectionShape => "the projection's shape is wrong",
            Error::BadAffineMetadata => "the affine metadata is wrong",
            Error::MissingTensor => "the checkpoint has no tensor",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// One packed lane layout: the packed words and the (scale, bias) pairs,
/// the n/k/tile/slices the launches read (upstream projection.zig:6
/// Linear).
#[derive(Clone)]
pub struct Linear {
    pub words: Buffer,
    pub pairs: Buffer,
    pub n: u32,
    pub k: u32,
    pub tile: u32,
    pub slices: u32,
    /// the no-tensor-unit path's own row-major weights (upstream
    /// projection.zig:8  Linear.raw — row.Weights whole)
    pub raw: Option<row::Weights>,
}

/// The rows path's weights (upstream row_projection.zig's Weights, the
/// fields the quant launches read).
#[derive(Clone)]


/// A GDN mixer's Metal pieces (upstream gpu_weights.zig:10  Gdn).
pub struct Gdn {
    pub qkv: Linear,
    pub zba: Linear,
    pub out: Linear,
    pub conv: Tensor,
    pub a_log: Tensor,
    pub dt: Tensor,
    pub norm: Tensor,
}

/// A sparse attention mixer's Metal pieces (upstream gpu_weights.zig:11
/// Attention).
pub struct Attention {
    pub q: Linear,
    pub kv: Linear,
    pub out: Linear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

/// One layer's Metal pieces (upstream gpu_weights.zig:12  Layer).
pub struct Layer {
    pub norm: Tensor,
    pub post_norm: Tensor,
    pub gu: Linear,
    pub down: Linear,
    pub mixer: Mixer,
}

/// The Metal graph (upstream gpu_weights.zig:14  Weights; the affine
/// layouts own their buffers, the scalars borrow the checkpoint's).
pub struct Weights {
    pub layers: Vec<Layer>,
    pub embed: Triple,
    pub norm: Tensor,
    pub head: Linear,
    /// the affine layouts' buffers, freed together
    pub owned: Vec<Buffer>,
}

/// One quantized triple's exact metadata (upstream gpu_weights.zig:49
/// quant — the u32 words at [n, k/8], the bf16 scales/biases at [n, k/64]).
fn quant(ck: &Checkpoint, module: &str, n: usize, k: usize) -> Result<Triple, Error> {
    let w = ck
        .get(&format!("{module}.weight"))
        .map_err(|_| Error::MissingTensor)?;
    let s = ck
        .get(&format!("{module}.scales"))
        .map_err(|_| Error::MissingTensor)?;
    let b = ck
        .get(&format!("{module}.biases"))
        .map_err(|_| Error::MissingTensor)?;
    for (t, dtype, shape) in [
        (&w, DType::U32, vec![n, k / 8]),
        (&s, DType::BF16, vec![n, k / 64]),
        (&b, DType::BF16, vec![n, k / 64]),
    ] {
        if t.dtype != dtype || t.shape != shape {
            return Err(Error::BadNativeTensor);
        }
    }
    Ok(Triple { weight: w, scales: s, biases: b })
}

/// The NT32 packing walk over one or more members (upstream
/// projection.zig:42  prepare, the tensor-unit path and the rows path).
pub fn prepare(
    device: &Device,
    owned: &mut Vec<Buffer>,
    parts: &[Triple],
    tile: u32,
) -> Result<Linear, Error> {
    if tile != 32 || parts.is_empty() {
        return Err(Error::BadProjectionShape);
    }
    let k = parts[0].weight.shape[1] * 8;
    let mut slices =
        projection::split(parts[0].weight.shape[0], k).map_err(|_| Error::BadProjectionShape)?;
    let mut n = 0usize;
    for p in parts {
        let rows = p.weight.shape[0];
        if p.weight.shape.len() != 2
            || p.weight.shape[1] * 8 != k
            || rows % 4 != 0
            || projection::split(rows, k).map_err(|_| Error::BadProjectionShape)? != slices
        {
            return Err(Error::BadProjectionShape);
        }
        if p.scales.dtype != DType::BF16
            || p.biases.dtype != DType::BF16
            || p.scales.shape != vec![rows, k / 64]
            || p.biases.shape != vec![rows, k / 64]
        {
            return Err(Error::BadAffineMetadata);
        }
        n = n.checked_add(rows).ok_or(Error::BadProjectionShape)?;
    }
    if n % tile as usize != 0 {
        return Err(Error::BadProjectionShape);
    }
    if !device.tensor_units() {
        return prepare_rows(device, owned, parts, n, k, tile, slices);
    }
    slices = projection::m5_split(n, k).unwrap_or(slices);
    let opts = MTLResourceOptions::StorageModeShared;
    let mut w = device.buffer_with_options(n * k / 2, opts);
    owned.push(w.clone());
    let mut sb = device.buffer_with_options(n * (k / 64) * 4, opts);
    owned.push(sb.clone());
    // the packing walk: each member's rows into the tile-major layout, the
    // (scale, bias) pairs group-major
    let dst = w.bytes_mut();
    let pair = sb.bytes_mut();
    let mut base = 0usize;
    for p in parts {
        let rows = p.weight.shape[0];
        let words_bytes = p.weight.host::<u8>();
        assert_eq!(words_bytes.as_ptr() as usize % 4, 0, "the words' offset is aligned");
        let words: &[u32] = unsafe {
            std::slice::from_raw_parts(words_bytes.as_ptr() as *const u32, rows * k / 8)
        };
        assert_eq!(
            p.scales.host::<u8>().as_ptr() as usize % 2,
            0,
            "the scales' offset is aligned"
        );
        let scales: &[u16] = unsafe {
            std::slice::from_raw_parts(p.scales.host::<u8>().as_ptr() as *const u16, rows * (k / 64))
        };
        let biases: &[u16] = unsafe {
            std::slice::from_raw_parts(p.biases.host::<u8>().as_ptr() as *const u16, rows * (k / 64))
        };
        let dst32: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u32, dst.len() / 4) };
        let pair16: &mut [u16] =
            unsafe { std::slice::from_raw_parts_mut(pair.as_mut_ptr() as *mut u16, pair.len() / 2) };
        for r in 0..rows {
            for g in 0..k / 64 {
                let src = r * (k / 8) + g * 8;
                let to = projection::packed_index(base, r, tile as usize, k, g);
                dst32[to..to + 8].copy_from_slice(&words[src..src + 8]);
                pair16[(g * n + base + r) * 2] = scales[r * (k / 64) + g];
                pair16[(g * n + base + r) * 2 + 1] = biases[r * (k / 64) + g];
            }
        }
        base += rows;
    }
    Ok(Linear {
        words: w,
        pairs: sb,
        n: n as u32,
        k: k as u32,
        tile,
        slices,
        raw: None,
    })
}

/// The no-tensor-unit path: the checkpoint's own row-major bytes copied
/// whole, the row weights validated (upstream projection.zig:92
/// prepareRows).
fn prepare_rows(
    device: &Device,
    owned: &mut Vec<Buffer>,
    parts: &[Triple],
    n: usize,
    k: usize,
    tile: u32,
    slices: u32,
) -> Result<Linear, Error> {
    let opts = MTLResourceOptions::StorageModeShared;
    let mut w = device.buffer_with_options(n * k / 2, opts);
    owned.push(w.clone());
    let mut scale = device.buffer_with_options(n * (k / 64) * 2, opts);
    owned.push(scale.clone());
    let mut bias = device.buffer_with_options(n * (k / 64) * 2, opts);
    owned.push(bias.clone());
    let mut base = 0usize;
    for p in parts {
        let rows = p.weight.shape[0];
        w.bytes_mut()[base * k / 2..(base + rows) * k / 2]
            .copy_from_slice(p.weight.host::<u8>());
        scale.bytes_mut()[base * (k / 64) * 2..(base + rows) * (k / 64) * 2]
            .copy_from_slice(p.scales.host::<u8>());
        bias.bytes_mut()[base * (k / 64) * 2..(base + rows) * (k / 64) * 2]
            .copy_from_slice(p.biases.host::<u8>());
        base += rows;
    }
    let raw = row::Weights {
        w: w.clone(),
        w_off: 0,
        scales: scale.clone(),
        s_off: 0,
        biases: bias.clone(),
        b_off: 0,
        n,
        k,
        group: 64,
        bits: 4,
        sum: row::Sum::F32,
    };
    raw.validate().map_err(|_| Error::BadProjectionShape)?;
    Ok(Linear {
        words: w.clone(),
        pairs: scale,
        n: n as u32,
        k: k as u32,
        tile,
        slices,
        raw: Some(raw),
    })
}

/// The Metal graph's load (upstream gpu_weights.zig:96  load).
pub fn load(device: &Device, ck: &Checkpoint, c: &Config) -> Result<Weights, Error> {
    let prefix: &str = if ck.has("language_model.model.embed_tokens.weight") {
        if ck.has("model.embed_tokens.weight") {
            return Err(Error::AmbiguousTextNamespace);
        }
        "language_model."
    } else if ck.has("model.embed_tokens.weight") {
        ""
    } else {
        return Err(Error::MissingTextNamespace);
    };
    let mut owned: Vec<Buffer> = Vec::new();
    let mut layers = Vec::with_capacity(c.layers);
    for i in 0..c.layers {
        let p = format!("{prefix}model.layers.{i}");
        let gate = quant(ck, &format!("{p}.mlp.gate_proj"), c.intermediate, c.hidden)?;
        let up = quant(ck, &format!("{p}.mlp.up_proj"), c.intermediate, c.hidden)?;
        let tensor = |suffix: &str, shape: Vec<usize>| -> Result<Tensor, Error> {
            let t = ck.get(&format!("{p}.{suffix}")).map_err(|_| Error::MissingTensor)?;
            if t.shape != shape {
                return Err(Error::BadNativeTensor);
            }
            Ok(t)
        };
        let mixer = match c.kind(i) {
            Kind::Linear => Mixer::Linear(Gdn {
                qkv: one(
                    device,
                    &mut owned,
                    ck,
                    &format!("{p}.linear_attn.in_proj_qkv"),
                    c.gdn_qkv_dim(),
                    c.hidden,
                    32,
                )?,
                zba: prepare(
                    device,
                    &mut owned,
                    &[
                        quant(ck, &format!("{p}.linear_attn.in_proj_z"), c.gdn_value_dim(), c.hidden)?,
                        quant(ck, &format!("{p}.linear_attn.in_proj_b"), c.v_heads, c.hidden)?,
                        quant(ck, &format!("{p}.linear_attn.in_proj_a"), c.v_heads, c.hidden)?,
                    ],
                    32,
                )?,
                out: one(
                    device,
                    &mut owned,
                    ck,
                    &format!("{p}.linear_attn.out_proj"),
                    c.hidden,
                    c.gdn_value_dim(),
                    32,
                )?,
                conv: tensor("linear_attn.conv1d.weight", vec![c.gdn_qkv_dim(), c.conv_kernel, 1])?,
                a_log: tensor("linear_attn.A_log", vec![c.v_heads])?,
                dt: tensor("linear_attn.dt_bias", vec![c.v_heads])?,
                norm: tensor("linear_attn.norm.weight", vec![c.dv])?,
            }),
            Kind::Attention => Mixer::Attention(Attention {
                q: one(
                    device,
                    &mut owned,
                    ck,
                    &format!("{p}.self_attn.q_proj"),
                    c.q_dim(),
                    c.hidden,
                    32,
                )?,
                kv: prepare(
                    device,
                    &mut owned,
                    &[
                        quant(ck, &format!("{p}.self_attn.k_proj"), c.kv_dim(), c.hidden)?,
                        quant(ck, &format!("{p}.self_attn.v_proj"), c.kv_dim(), c.hidden)?,
                    ],
                    32,
                )?,
                out: one(
                    device,
                    &mut owned,
                    ck,
                    &format!("{p}.self_attn.o_proj"),
                    c.hidden,
                    c.heads * c.head_dim,
                    32,
                )?,
                q_norm: tensor("self_attn.q_norm.weight", vec![c.head_dim])?,
                k_norm: tensor("self_attn.k_norm.weight", vec![c.head_dim])?,
            }),
        };
        layers.push(Layer {
            norm: tensor("input_layernorm.weight", vec![c.hidden])?,
            post_norm: tensor("post_attention_layernorm.weight", vec![c.hidden])?,
            gu: prepare(device, &mut owned, &[gate, up], 32)?,
            down: one(
                device,
                &mut owned,
                ck,
                &format!("{p}.mlp.down_proj"),
                c.hidden,
                c.intermediate,
                32,
            )?,
            mixer,
        });
    }
    let embed = quant(ck, &format!("{prefix}model.embed_tokens"), c.vocab, c.hidden)?;
    let norm = ck
        .get(&format!("{prefix}model.norm.weight"))
        .map_err(|_| Error::MissingTensor)?;
    let head = one(device, &mut owned, ck, &format!("{prefix}lm_head"), c.vocab, c.hidden, 32)?;
    if device.tensor_units() {
        lane_order(device, &layers, &head)?;
    }
    Ok(Weights { layers, embed, norm, head, owned })
}

fn one(
    device: &Device,
    owned: &mut Vec<Buffer>,
    ck: &Checkpoint,
    module: &str,
    n: usize,
    k: usize,
    tile: u32,
) -> Result<Linear, Error> {
    let parts = vec![quant(ck, module, n, k)?];
    prepare(device, owned, &parts, tile)
}

/// Tensor-unit projections leave load in lane_projection.reg_layout, the
/// order quant_gpu's reg kernel reads (upstream gpu_weights.zig:120
/// laneOrder).
fn lane_order(device: &Device, layers: &[Layer], head: &Linear) -> Result<(), Error> {
    // the reg order's jobs borrow the packed words' buffers; the order
    // kernel rewrites them in place
    let mut words: Vec<&tensorfold_metal::Buffer> = Vec::new();
    for l in layers {
        let list: Vec<&Linear> = match &l.mixer {
            Mixer::Linear(g) => vec![&g.qkv, &g.zba, &g.out, &l.gu, &l.down],
            Mixer::Attention(t) => vec![&t.q, &t.kv, &t.out, &l.gu, &l.down],
        };
        for p in list {
            words.push(&p.words);
        }
    }
    words.push(&head.words);
    // the dims ride the jobs' n/k with the shapes
    let jobs: Vec<lane::Order<'_>> = {
        let mut jobs: Vec<lane::Order<'_>> = Vec::with_capacity(words.len());
        let mut idx = 0usize;
        for l in layers {
            let list: Vec<&Linear> = match &l.mixer {
                Mixer::Linear(g) => vec![&g.qkv, &g.zba, &g.out, &l.gu, &l.down],
                Mixer::Attention(t) => vec![&t.q, &t.kv, &t.out, &l.gu, &l.down],
            };
            for p in list {
                jobs.push(lane::Order {
                    w: lane::Ref { buf: words[idx], off: 0 },
                    n: p.n as usize,
                    k: p.k as usize,
                });
                idx += 1;
            }
        }
        jobs.push(lane::Order {
            w: lane::Ref { buf: words[idx], off: 0 },
            n: head.n as usize,
            k: head.k as usize,
        });
        jobs
    };
    lane::reg_order(device, &jobs).map_err(|_| Error::BadProjectionShape)
}

/// The checkpoint tensor's buffer view (upstream gpu_weights.zig:131  ref).
pub fn ref_of(t: &Tensor) -> crate::glue_gpu::Ref {
    crate::glue_gpu::Ref { buffer: t.buffer.clone(), offset: t.offset }
}
