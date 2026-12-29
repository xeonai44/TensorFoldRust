//! ERNIE 5.5's weights in the device layouts, packed on the host from the model
//! folder, as the layer gates upload them.
//!
//! Port of `zig/src/families/ernie5_5/pack.zig` (347 lines) and its host tests
//! `pack_test.zig` (322 lines, 8 tests). All production functions here are the
//! host packing surface: they read mapped checkpoint tensors and return owned
//! `Vec`s (upstream's allocator slices). The tile packers come from
//! `tensorfold_cuda::fp8`/`tensorfold_cuda::qmmf`; because the Rust `cuda::fp8`
//! exposes `pack_scales` (origin 0,0) but not upstream's origin-aware
//! `packScalesAt`, the private [`pack_scales_at`] mirrors `cuda/fp8.zig:38`.
//! No device upload is performed or needed.

use tensorfold_core::bf16_round;
use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::quant::fp8 as core_fp8;
use tensorfold_cuda::fp8;
use tensorfold_cuda::qmmf;
use tensorfold_safetensors::DType;

use crate::config::Config;

/// The pack's refusals: checkpoint errors, wrong tensor dtype/shape/bounds, or
/// a slice off the lane's input groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Checkpoint(CheckpointError),
    UnexpectedTensor,
    LaneShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Checkpoint(e) => e.fmt(f),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
            Error::LaneShape => f.write_str("LaneShape"),
        }
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        Error::Checkpoint(e)
    }
}

type Result<T> = std::result::Result<T, Error>;

/// A block-FP8 projection in the lane's layout (`cuda/fp8.zig`): codes
/// `[padded(n)][k]` in fragment order, fp32 tiles.
///
/// Upstream: `pack.zig:11  pub const Fp8`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fp8 {
    pub codes: Vec<u8>,
    pub tiles: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// `packScales` of rows `[row0, row0+n)` and inputs `[k0, k0+k)` of a
/// `rows x cols` matrix, from the whole's block scales.
///
/// Upstream: `cuda/fp8.zig:38  pub fn packScalesAt` (the Rust `tensorfold-cuda`
/// `fp8` module currently carries only the origin-0 `pack_scales`).
#[allow(clippy::too_many_arguments)] // mirrors upstream's parameter list
fn pack_scales_at(
    out: &mut [f32],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    row0: usize,
    k0: usize,
    n: usize,
    k: usize,
) {
    let npad = fp8::padded(n);
    let kg = k / fp8::GROUP;
    let kb = cols.div_ceil(fp8::BLOCK);
    debug_assert_eq!(out.len(), npad * kg);
    debug_assert_eq!(scale_inv.len(), rows.div_ceil(fp8::BLOCK) * kb);
    debug_assert!(
        row0 + n <= rows
            && k0 + k <= cols
            && k0 % fp8::GROUP == 0
            && k % fp8::GROUP == 0
    );
    for t in 0..npad / 64 {
        for g in 0..kg {
            for c in 0..64 {
                let row = t * 64 + c;
                out[(t * kg + g) * 64 + c] = if row < n {
                    scale_inv
                        [((row0 + row) / fp8::BLOCK) * kb + (k0 + g * fp8::GROUP) / fp8::BLOCK]
                } else {
                    1.0
                };
            }
        }
    }
}

/// Rows `[row0, row0 + n)` and inputs `[k0, k0 + k)` of the e4m3 `name` and its
/// `name_scale_inv`, packed for the lane.
///
/// Upstream: `pack.zig:17  pub fn slice`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] when `name` is not e4m3 rank-2 covering the
/// slice or its scale is not the whole's fp32 block scales;
/// [`Error::LaneShape`] off the 64-input groups; or a checkpoint refusal.
pub fn slice(
    ck: &Checkpoint,
    name: &str,
    row0: usize,
    n: usize,
    k0: usize,
    k: usize,
) -> Result<Fp8> {
    let w = ck.get(name)?;
    if w.dtype != DType::F8E4M3
        || w.rank() != 2
        || row0 + n > w.shape[0]
        || k0 + k > w.shape[1]
    {
        return Err(Error::UnexpectedTensor);
    }
    if k == 0 || k % fp8::GROUP != 0 || k0 % fp8::GROUP != 0 {
        return Err(Error::LaneShape);
    }
    let rows = w.shape[0];
    let cols = w.shape[1];
    let scale_name = format!("{name}_scale_inv");
    let s = ck.get(&scale_name)?;
    let blocks = rows.div_ceil(fp8::BLOCK) * cols.div_ceil(fp8::BLOCK);
    if s.dtype != DType::F32 || s.data.len() != blocks * 4 {
        return Err(Error::UnexpectedTensor);
    }
    // A mapped tensor need not sit on 4 bytes: decode little-endian.
    let inv: Vec<f32> = s
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut sub = vec![0u8; n * k];
    for i in 0..n {
        let src = (row0 + i) * cols + k0;
        sub[i * k..(i + 1) * k].copy_from_slice(&w.data[src..src + k]);
    }
    let mut codes = vec![0u8; fp8::padded(n) * k];
    fp8::pack_codes(&mut codes, &sub, n, k);
    let mut tiles = vec![0f32; fp8::padded(n) * (k / fp8::GROUP)];
    pack_scales_at(&mut tiles, &inv, rows, cols, row0, k0, n, k);
    Ok(Fp8 {
        codes,
        tiles,
        n,
        k,
    })
}

/// Each of two ranks' rows of `name`: rows `[i n, (i + 1) n)` and every input.
fn ranks(ck: &Checkpoint, name: &str, n: usize) -> Result<[Fp8; 2]> {
    let cols = {
        let w = ck.get(name)?;
        if w.rank() != 2 || w.shape[0] != 2 * n {
            return Err(Error::UnexpectedTensor);
        }
        w.shape[1]
    };
    Ok([
        slice(ck, name, 0, n, 0, cols)?,
        slice(ck, name, n, n, 0, cols)?,
    ])
}

/// The whole of `name`.
fn whole(ck: &Checkpoint, name: &str) -> Result<Fp8> {
    let (rows, cols) = {
        let w = ck.get(name)?;
        if w.rank() != 2 {
            return Err(Error::UnexpectedTensor);
        }
        (w.shape[0], w.shape[1])
    };
    slice(ck, name, 0, rows, 0, cols)
}

/// `name`'s bytes as stored, held to its dtype and element count.
fn stored<'a>(ck: &'a Checkpoint, name: &str, dtype: DType, count: usize) -> Result<&'a [u8]> {
    let w = ck.get(name)?;
    if w.dtype != dtype || w.data.len() != count * dtype.size() {
        return Err(Error::UnexpectedTensor);
    }
    Ok(w.data)
}

/// A bf16 `[rows, any]` matrix as stored (the VHA mixers, whose rank the
/// checkpoint sets).
fn rows_of<'a>(ck: &'a Checkpoint, name: &str, rows: usize) -> Result<&'a [u8]> {
    let w = ck.get(name)?;
    if w.dtype != DType::BF16 || w.rank() != 2 || w.shape[0] != rows {
        return Err(Error::UnexpectedTensor);
    }
    Ok(w.data)
}

fn named(pre: &str, tail: &str) -> String {
    format!("{pre}{tail}")
}

/// A bf16 vector of `count` widened to fp32, exactly.
fn widen(ck: &Checkpoint, name: &str, count: usize) -> Result<Vec<f32>> {
    let bytes = stored(ck, name, DType::BF16, count)?;
    let mut out = Vec::with_capacity(count);
    for pair in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        out.push(f32::from_bits(u32::from(bits) << 16));
    }
    Ok(out)
}

fn u16s_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// An HCA layer's attention on one GPU as `ernie5_5-layer-hca` uploads it.
///
/// Upstream: `pack.zig:86  pub const Hca`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hca {
    pub q_down: Fp8,
    pub kv: Fp8,
    pub q_up: Fp8,
    pub wa: Vec<Fp8>, // linear_o_group_proj, a group's rows each
    pub gate: Fp8,
    pub wb: [Fp8; 2], // o_proj's inputs of the first half of the groups, then the second
    pub q_up_ranks: [Fp8; 2], // at world 2, each rank's heads' rows of q_up and its groups' rows of the gate
    pub gate_ranks: [Fp8; 2],
    pub ckv: Vec<u16>, // the compressor's linear_wkv then linear_wgate rows, bf16 in the lane's layout
    pub q_norm: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub c_norm: Vec<u8>, // bf16 as stored, as the ones below
    pub ape: Vec<u8>,    // fp32 [ratio, head_dim]
    pub sinks: Vec<u8>,  // fp32 [heads]
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Layer `layer`'s HCA attention from the folder.
///
/// Upstream: `pack.zig:106  pub fn hca`.
///
/// # Errors
/// As [`slice`] and the tensor checks.
pub fn hca(ck: &Checkpoint, c: &Config, layer: usize) -> Result<Hca> {
    let h = &c.hca;
    let hidden = c.hidden as usize;
    let hd = h.head_dim as usize;
    let grouped = h.o_groups as usize * h.o_lora as usize;
    let pre = format!("model.layers.{layer}.self_attn.");
    let mut wa = Vec::with_capacity(h.o_groups as usize);
    for i in 0..h.o_groups as usize {
        let per = (h.heads / h.o_groups) as usize * hd;
        wa.push(slice(
            ck,
            &named(&pre, "linear_o_group_proj"),
            i * h.o_lora as usize,
            h.o_lora as usize,
            0,
            per,
        )?);
    }
    let wb = [
        slice(
            ck,
            &named(&pre, "o_proj.weight"),
            0,
            hidden,
            0,
            grouped / 2,
        )?,
        slice(
            ck,
            &named(&pre, "o_proj.weight"),
            0,
            hidden,
            grouped / 2,
            grouped / 2,
        )?,
    ];
    if hidden % fp8::GROUP != 0 {
        return Err(Error::LaneShape);
    }
    let mut both = vec![0u16; 2 * hd * hidden];
    for (i, w) in ["linear_wkv", "linear_wgate"].into_iter().enumerate() {
        let tail = format!("core_attention.compressor.{w}.weight");
        let bytes = stored(ck, &named(&pre, &tail), DType::BF16, hd * hidden)?;
        let vals = u16s_le(bytes);
        both[i * hd * hidden..(i + 1) * hd * hidden].copy_from_slice(&vals);
    }
    let mut ckv = vec![0u16; fp8::padded(2 * hd) * hidden];
    qmmf::pack_bf16(&mut ckv, &both, 2 * hd, hidden);
    let ape_rows = {
        let ape = ck.get(&named(&pre, "core_attention.compressor.ape"))?;
        if ape.rank() != 2 {
            return Err(Error::UnexpectedTensor);
        }
        ape.shape[0]
    };
    Ok(Hca {
        q_down: whole(ck, &named(&pre, "linear_q_down_proj.weight"))?,
        kv: whole(ck, &named(&pre, "linear_kv_proj.weight"))?,
        q_up: whole(ck, &named(&pre, "linear_q_up_proj.weight"))?,
        wa,
        gate: whole(ck, &named(&pre, "gate_proj.weight"))?,
        wb,
        q_up_ranks: ranks(
            ck,
            &named(&pre, "linear_q_up_proj.weight"),
            (h.heads / 2) as usize * hd,
        )?,
        gate_ranks: ranks(ck, &named(&pre, "gate_proj.weight"), grouped / 2)?,
        ckv,
        q_norm: widen(ck, &named(&pre, "q_layernorm.weight"), h.q_lora as usize)?,
        kv_norm: widen(ck, &named(&pre, "kv_layernorm.weight"), hd)?,
        c_norm: stored(
            ck,
            &named(&pre, "core_attention.compressor.norm.weight"),
            DType::BF16,
            hd,
        )?
        .to_vec(),
        ape: stored(
            ck,
            &named(&pre, "core_attention.compressor.ape"),
            DType::F32,
            ape_rows * hd,
        )?
        .to_vec(),
        sinks: stored(
            ck,
            &named(&pre, "core_attention.attn_sink"),
            DType::F32,
            h.heads as usize,
        )?
        .to_vec(),
        u: rows_of(ck, &named(&pre, "vha_postmix_U"), h.heads as usize)?.to_vec(),
        v: rows_of(ck, &named(&pre, "vha_postmix_V"), h.heads as usize)?.to_vec(),
    })
}

/// A bf16 `[n, k]` matrix in the lane's bf16 layout, rows padded as the lane
/// reads them.
fn bf16_lane(ck: &Checkpoint, name: &str, n: usize, k: usize) -> Result<Vec<u16>> {
    if k % fp8::GROUP != 0 {
        return Err(Error::LaneShape);
    }
    let bytes = stored(ck, name, DType::BF16, n * k)?;
    let w = u16s_le(bytes);
    let mut out = vec![0u16; fp8::padded(n) * k];
    qmmf::pack_bf16(&mut out, &w, n, k);
    Ok(out)
}

/// A DSA layer's attention on one GPU as `ernie5_5-layer-dsa` uploads it.
///
/// Upstream: `pack.zig:157  pub const Dsa`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dsa {
    pub q_a: Fp8,
    pub kv_a: Fp8,
    pub q_b: Fp8,
    pub gate: Fp8,
    pub ix_q: Fp8,       // the indexer's wq_b
    pub wo: [Fp8; 2],    // o_proj's inputs of the first half of the heads, then the second
    pub q_b_ranks: [Fp8; 2], // at world 2, each rank's heads' rows of q_b and of the gate
    pub gate_ranks: [Fp8; 2],
    pub ix_k: Vec<u16>,  // the indexer's wk and weights_proj, bf16 in the lane's layout
    pub ix_w: Vec<u16>,
    pub q_norm: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>, // softmax_offset, widened
    pub k_w: Vec<u8>,    // the indexer's k_norm weight and bias, bf16 as stored, as u and v
    pub k_b: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub wk: Vec<u16>, // kv_b dequantized and rounded to bf16, split by head: [heads][nope][kv_lora]
    pub wv: Vec<u16>, // and [heads][value][kv_lora]
}

/// Layer `layer`'s DSA attention from the folder.
///
/// Upstream: `pack.zig:176  pub fn dsa`.
///
/// # Errors
/// As [`slice`], [`bf16_lane`] and the tensor checks.
pub fn dsa(ck: &Checkpoint, c: &Config, layer: usize) -> Result<Dsa> {
    let m = &c.mla;
    let ix = &c.index;
    let hidden = c.hidden as usize;
    let wide = m.heads as usize * m.value as usize;
    let pre = format!("model.layers.{layer}.self_attn.");
    let wo = [
        slice(
            ck,
            &named(&pre, "o_proj.weight"),
            0,
            hidden,
            0,
            wide / 2,
        )?,
        slice(
            ck,
            &named(&pre, "o_proj.weight"),
            0,
            hidden,
            wide / 2,
            wide / 2,
        )?,
    ];
    let kv_b = named(&pre, "kv_b_proj.weight");
    let rows = m.heads as usize * (m.nope as usize + m.value as usize);
    let kl = m.kv_lora as usize;
    let bc = kl.div_ceil(fp8::BLOCK);
    let (wk, wv) = {
        let w = ck.get(&kv_b)?;
        if w.dtype != DType::F8E4M3 || w.data.len() != rows * kl {
            return Err(Error::UnexpectedTensor);
        }
        let scale_name = format!("{kv_b}_scale_inv");
        let s = stored(
            ck,
            &scale_name,
            DType::F32,
            rows.div_ceil(fp8::BLOCK) * bc,
        )?;
        let mut wk = vec![0u16; m.heads as usize * m.nope as usize * kl];
        let mut wv = vec![0u16; wide * kl];
        for h in 0..m.heads as usize {
            for n in 0..(m.nope + m.value) as usize {
                for k in 0..kl {
                    let r = h * (m.nope as usize + m.value as usize) + n;
                    let bi = (r / fp8::BLOCK) * bc + k / fp8::BLOCK;
                    let inv = f32::from_le_bytes([
                        s[4 * bi],
                        s[4 * bi + 1],
                        s[4 * bi + 2],
                        s[4 * bi + 3],
                    ]);
                    let value = (core_fp8::e4m3(w.data[r * kl + k]) * f64::from(inv)) as f32;
                    let x = bf16_round::bits(value);
                    if n < m.nope as usize {
                        wk[(h * m.nope as usize + n) * kl + k] = x;
                    } else {
                        wv[(h * m.value as usize + n - m.nope as usize) * kl + k] = x;
                    }
                }
            }
        }
        (wk, wv)
    };
    let ixp = "core_attention.indexer.";
    Ok(Dsa {
        q_a: whole(ck, &named(&pre, "q_a_proj.weight"))?,
        kv_a: whole(ck, &named(&pre, "kv_a_proj_with_mqa.weight"))?,
        q_b: whole(ck, &named(&pre, "q_b_proj.weight"))?,
        gate: whole(ck, &named(&pre, "gate_proj.weight"))?,
        q_b_ranks: ranks(
            ck,
            &named(&pre, "q_b_proj.weight"),
            m.heads as usize / 2 * (m.nope as usize + m.rope as usize),
        )?,
        gate_ranks: ranks(ck, &named(&pre, "gate_proj.weight"), wide / 2)?,
        ix_q: whole(ck, &named(&pre, &format!("{ixp}wq_b.weight")))?,
        wo,
        ix_k: bf16_lane(
            ck,
            &named(&pre, &format!("{ixp}wk.weight")),
            ix.dim as usize,
            hidden,
        )?,
        ix_w: bf16_lane(
            ck,
            &named(&pre, &format!("{ixp}weights_proj.weight")),
            ix.heads as usize,
            hidden,
        )?,
        q_norm: widen(
            ck,
            &named(&pre, "q_a_layernorm.weight"),
            m.q_lora as usize,
        )?,
        kv_norm: widen(ck, &named(&pre, "kv_a_layernorm.weight"), kl)?,
        sinks: widen(
            ck,
            &named(&pre, "core_attention.softmax_offset"),
            m.heads as usize,
        )?,
        k_w: stored(
            ck,
            &named(&pre, &format!("{ixp}k_norm.weight")),
            DType::BF16,
            ix.dim as usize,
        )?
        .to_vec(),
        k_b: stored(
            ck,
            &named(&pre, &format!("{ixp}k_norm.bias")),
            DType::BF16,
            ix.dim as usize,
        )?
        .to_vec(),
        u: rows_of(ck, &named(&pre, "vha_postmix_U"), m.heads as usize)?.to_vec(),
        v: rows_of(ck, &named(&pre, "vha_postmix_V"), m.heads as usize)?.to_vec(),
        wk,
        wv,
    })
}

/// A dense layer's SiTU-GLU feed-forward on one GPU, split as o_proj is.
///
/// Upstream: `pack.zig:232  pub const Dense`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    pub gate: Fp8,
    pub up: Fp8,
    pub down: [Fp8; 2], // down's inputs in the two ranks' halves
    pub gate_ranks: [Fp8; 2], // at world 2, each rank's half of the columns
    pub up_ranks: [Fp8; 2],
}

/// Layer `layer`'s dense feed-forward from the folder.
///
/// Upstream: `pack.zig:241  pub fn dense`.
///
/// # Errors
/// As [`slice`] and [`ranks`].
pub fn dense(ck: &Checkpoint, c: &Config, layer: usize) -> Result<Dense> {
    let inter = c.moe.dense_inter as usize;
    let pre = format!("model.layers.{layer}.mlp.");
    let down = [
        slice(
            ck,
            &named(&pre, "down_proj.weight"),
            0,
            c.hidden as usize,
            0,
            inter / 2,
        )?,
        slice(
            ck,
            &named(&pre, "down_proj.weight"),
            0,
            c.hidden as usize,
            inter / 2,
            inter / 2,
        )?,
    ];
    Ok(Dense {
        gate: whole(ck, &named(&pre, "gate_proj.weight"))?,
        up: whole(ck, &named(&pre, "up_proj.weight"))?,
        down,
        gate_ranks: ranks(ck, &named(&pre, "gate_proj.weight"), inter / 2)?,
        up_ranks: ranks(ck, &named(&pre, "up_proj.weight"), inter / 2)?,
    })
}

/// fp32 `[rows, cols]` as stored, read as its transpose `[cols][rows]`: the
/// mHC kernels' mapping and fold weights.
fn turned(ck: &Checkpoint, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let bytes = stored(ck, name, DType::F32, rows * cols)?;
    let mut out = vec![0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let at = 4 * (i * cols + j);
            out[j * rows + i] =
                f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        }
    }
    Ok(out)
}

fn scalar(ck: &Checkpoint, name: &str) -> Result<f32> {
    let bytes = stored(ck, name, DType::F32, 1)?;
    let b: [u8; 4] = bytes.try_into().map_err(|_| Error::UnexpectedTensor)?;
    Ok(f32::from_le_bytes(b))
}

/// Upstream: `pack.zig:270  pub const Side`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Attention,
    Mlp,
}

/// One side's hyper connection: `mapping_proj` as `[mixes][streams x hidden]`,
/// alpha_pre, _post, _res, the bias, the norm.
///
/// Upstream: `pack.zig:273  pub const Hyper`.
#[derive(Clone, Debug, PartialEq)]
pub struct Hyper {
    pub fnw: Vec<f32>,
    pub fnb: Vec<f32>, // layer 0's attention side: fnw's 4 stream blocks added (the broadcast entry's), else empty
    pub scale: [f32; 3],
    pub base: Vec<u8>, // fp32 [mixes] as stored
    pub norm: Vec<u8>, // the side's RMSNorm weight, bf16 as stored
}

/// Layer `layer`'s hyper connection on `side` from the folder.
///
/// Upstream: `pack.zig:283  pub fn hyper`.
///
/// # Errors
/// As [`turned`], [`stored`] and [`scalar`].
pub fn hyper(ck: &Checkpoint, c: &Config, layer: usize, side: Side) -> Result<Hyper> {
    let s = c.hc.streams as usize;
    let hidden = c.hidden as usize;
    let wide = s * hidden;
    let mixes = 2 * s + s * s;
    let side_name = match side {
        Side::Attention => "self_attention_hyper_connection",
        Side::Mlp => "mlp_hyper_connection",
    };
    let pre = format!("model.layers.{layer}.{side_name}.");
    let mut scale = [0f32; 3];
    for (i, m) in ["alpha_pre", "alpha_post", "alpha_res"].into_iter().enumerate() {
        scale[i] = scalar(ck, &named(&pre, m))?;
    }
    let norm_side = match side {
        Side::Attention => "input_layernorm",
        Side::Mlp => "post_attention_layernorm",
    };
    let norm_name = format!("model.layers.{layer}.{norm_side}.weight");
    let fnw = turned(ck, &named(&pre, "mapping_proj.weight"), wide, mixes)?;
    // layer 0's broadcast reads fnb [mixes][hidden]: the stream blocks added in fp32, s = 0 .. (vLLM-ERNIE's torch sum)
    let mut fnb: Vec<f32> = Vec::new();
    if layer == 0 && side == Side::Attention {
        fnb = vec![0f32; mixes * hidden];
        for m in 0..mixes {
            for d in 0..hidden {
                let mut acc: f32 = 0.0;
                for j in 0..s {
                    acc += fnw[m * wide + j * hidden + d];
                }
                fnb[m * hidden + d] = acc;
            }
        }
    }
    Ok(Hyper {
        fnw,
        fnb,
        scale,
        base: stored(ck, &named(&pre, "bias"), DType::F32, mixes)?.to_vec(),
        norm: stored(ck, &norm_name, DType::BF16, hidden)?.to_vec(),
    })
}

/// The model's ends: the embedding, the streams' fold into one row, the final
/// norm, the head and MultiMax.
///
/// Upstream: `pack.zig:320  pub const Ends`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ends {
    pub embed: Vec<u8>, // bf16 [vocab, hidden] as stored, as the head
    pub head: Vec<u8>,
    pub norm: Vec<f32>,
    pub ranges: [u16; 4], // MultiMax's pieces, bf16 as stored
    pub ts: [u16; 4],
    pub fold_fnw: Vec<f32>, // hc_head_fn as [streams][streams x hidden]
    pub fold_base: Vec<u8>, // fp32 [streams] as stored
    pub fold_scale: f32,
}

fn four(ck: &Checkpoint, name: &str) -> Result<[u16; 4]> {
    let bytes = stored(ck, name, DType::BF16, 4)?;
    let mut out = [0u16; 4];
    for (o, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *o = u16::from_le_bytes([pair[0], pair[1]]);
    }
    Ok(out)
}

/// Upstream: `pack.zig:336  pub fn ends`.
///
/// # Errors
/// As [`stored`], [`widen`], [`four`], [`turned`] and [`scalar`].
pub fn ends(ck: &Checkpoint, c: &Config) -> Result<Ends> {
    let s = c.hc.streams as usize;
    let table = c.vocab as usize * c.hidden as usize;
    let wide = s * c.hidden as usize;
    Ok(Ends {
        embed: stored(ck, "model.embed_tokens.weight", DType::BF16, table)?.to_vec(),
        head: stored(ck, "lm_head.weight", DType::BF16, table)?.to_vec(),
        norm: widen(ck, "model.norm.weight", c.hidden as usize)?,
        ranges: four(ck, "model.lm_head.multimax_ranges")?,
        ts: four(ck, "model.lm_head.multimax_ts")?,
        fold_fnw: turned(ck, "model.mhc_contract.hc_head_fn", wide, s)?,
        fold_base: stored(ck, "model.mhc_contract.hc_head_base", DType::F32, s)?.to_vec(),
        fold_scale: scalar(ck, "model.mhc_contract.hc_head_scale")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_edit::{edited, Edit, SMALL};
    use crate::load;
    use crate::load::fixture::{self, TempDir};
    use crate::synth;

    /// The small shape with inputs in the lane's groups of 64 and some slices
    /// starting in a second 128-wide scale block.
    const LANE_SMALL: &[Edit<'static>] = &[
        ("hidden_size", Some("128")),
        ("q_lora_rank", Some("64")),
        ("o_lora_rank", Some("128")),
        ("hybrid_mla_q_lora_rank", Some("64")),
        ("hybrid_mla_v_head_dim", Some("64")),
        ("intermediate_size", Some("256")),
    ];

    fn lane_small() -> Vec<Edit<'static>> {
        let mut v = SMALL.to_vec();
        v.extend_from_slice(LANE_SMALL);
        v
    }

    /// Rows `[row0, row0 + n)` and inputs `[k0, k0 + k)` of the synthetic
    /// block-FP8 `name` `[rows, cols]`, as `Fp8.upload` packs.
    fn want(
        name: &str,
        rows: usize,
        cols: usize,
        row0: usize,
        n: usize,
        k0: usize,
        k: usize,
    ) -> Fp8 {
        let mut codes = vec![0u8; rows * cols];
        synth::fill(
            name,
            DType::F8E4M3,
            &[rows as u64, cols as u64],
            0,
            &mut codes,
        )
        .expect("codes");
        let br = rows.div_ceil(128);
        let bc = cols.div_ceil(128);
        let mut inv_bytes = vec![0u8; br * bc * 4];
        synth::fill(
            &format!("{name}_scale_inv"),
            DType::F32,
            &[br as u64, bc as u64],
            0,
            &mut inv_bytes,
        )
        .expect("scales");
        let inv: Vec<f32> = inv_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut sub = vec![0u8; n * k];
        for i in 0..n {
            let src = (row0 + i) * cols + k0;
            sub[i * k..(i + 1) * k].copy_from_slice(&codes[src..src + k]);
        }
        let mut out = Fp8 {
            codes: vec![0u8; fp8::padded(n) * k],
            tiles: vec![0f32; fp8::padded(n) * (k / fp8::GROUP)],
            n,
            k,
        };
        fp8::pack_codes(&mut out.codes, &sub, n, k);
        pack_scales_at(&mut out.tiles, &inv, rows, cols, row0, k0, n, k);
        out
    }

    fn expect_fp8(want: &Fp8, got: &Fp8) {
        assert_eq!(want.n, got.n);
        assert_eq!(want.k, got.k);
        assert_eq!(want.codes, got.codes);
        assert_eq!(want.tiles, got.tiles);
    }

    fn bf16_of(name: &str, dims: &[u64]) -> Vec<u16> {
        let mut n: usize = 1;
        for d in dims {
            n *= *d as usize;
        }
        let mut bytes = vec![0u8; n * 2];
        synth::fill(name, DType::BF16, dims, 0, &mut bytes).expect("bf16");
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn bytes_of(xs: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn widened(xs: &[u16]) -> Vec<f32> {
        xs.iter()
            .map(|&v| f32::from_bits(u32::from(v) << 16))
            .collect()
    }

    struct Written {
        _tmp: TempDir,
        folder: Option<load::Folder>,
    }

    impl Written {
        fn ck(&self) -> &Checkpoint {
            &self.folder.as_ref().expect("folder").ck
        }

        fn config(&self) -> &Config {
            &self.folder.as_ref().expect("folder").config
        }
    }

    impl Drop for Written {
        fn drop(&mut self) {
            if let Some(f) = self.folder.take() {
                f.close();
            }
        }
    }

    fn written(edits: &[Edit<'_>]) -> Written {
        let tmp = TempDir::new("pack");
        let json = edited(edits).expect("edited");
        fixture::write(&tmp.path, &json, false).expect("fixture");
        let folder = load::open(&tmp.path).expect("open");
        Written {
            _tmp: tmp,
            folder: Some(folder),
        }
    }

    /// Mirrors `pack_test.zig:80  test "an HCA layer's attention packs as ernie5_5-layer-hca uploads it: groups, o_proj's two input halves, the compressor"`.
    #[test]
    fn an_hca_layers_attention_packs_as_the_layer_hca_gate_uploads_it() {
        let x = written(&lane_small());
        let c = x.config().clone();
        let h = c.hca;
        let hidden = c.hidden as usize;
        let hd = h.head_dim as usize;
        let ql = h.q_lora as usize;
        let grouped = h.o_groups as usize * h.o_lora as usize;
        let got = hca(x.ck(), &c, 0).expect("hca");
        let pre = "model.layers.0.self_attn.";
        expect_fp8(
            &want(
                &format!("{pre}linear_q_down_proj.weight"),
                ql,
                hidden,
                0,
                ql,
                0,
                hidden,
            ),
            &got.q_down,
        );
        expect_fp8(
            &want(
                &format!("{pre}linear_kv_proj.weight"),
                hd,
                hidden,
                0,
                hd,
                0,
                hidden,
            ),
            &got.kv,
        );
        let heads_hd = h.heads as usize * hd;
        expect_fp8(
            &want(
                &format!("{pre}linear_q_up_proj.weight"),
                heads_hd,
                ql,
                0,
                heads_hd,
                0,
                ql,
            ),
            &got.q_up,
        );
        let per = (h.heads / h.o_groups) as usize * hd;
        assert_eq!(h.o_groups as usize, got.wa.len());
        for (i, g) in got.wa.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}linear_o_group_proj"),
                    grouped,
                    per,
                    i * h.o_lora as usize,
                    h.o_lora as usize,
                    0,
                    per,
                ),
                g,
            );
        }
        expect_fp8(
            &want(
                &format!("{pre}gate_proj.weight"),
                grouped,
                ql,
                0,
                grouped,
                0,
                ql,
            ),
            &got.gate,
        );
        for (i, half) in got.wb.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}o_proj.weight"),
                    hidden,
                    grouped,
                    0,
                    hidden,
                    i * grouped / 2,
                    grouped / 2,
                ),
                half,
            );
        }
        let rq = (h.heads / 2) as usize * hd;
        for (i, r) in got.q_up_ranks.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}linear_q_up_proj.weight"),
                    heads_hd,
                    ql,
                    i * rq,
                    rq,
                    0,
                    ql,
                ),
                r,
            );
        }
        for (i, r) in got.gate_ranks.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}gate_proj.weight"),
                    grouped,
                    ql,
                    i * grouped / 2,
                    grouped / 2,
                    0,
                    ql,
                ),
                r,
            );
        }
        let cmp = format!("{pre}core_attention.compressor.");
        let mut both = vec![0u16; 2 * hd * hidden];
        let wkv = bf16_of(
            &format!("{cmp}linear_wkv.weight"),
            &[hd as u64, hidden as u64],
        );
        let wgate = bf16_of(
            &format!("{cmp}linear_wgate.weight"),
            &[hd as u64, hidden as u64],
        );
        both[..hd * hidden].copy_from_slice(&wkv);
        both[hd * hidden..].copy_from_slice(&wgate);
        let mut ckv = vec![0u16; fp8::padded(2 * hd) * hidden];
        qmmf::pack_bf16(&mut ckv, &both, 2 * hd, hidden);
        assert_eq!(ckv, got.ckv);
        assert_eq!(
            widened(&bf16_of(&format!("{pre}q_layernorm.weight"), &[ql as u64])),
            got.q_norm
        );
        assert_eq!(
            widened(&bf16_of(&format!("{pre}kv_layernorm.weight"), &[hd as u64])),
            got.kv_norm
        );
        assert_eq!(
            bytes_of(&bf16_of(
                &format!("{cmp}norm.weight"),
                &[hd as u64]
            )),
            got.c_norm
        );
        let mut ape = vec![0u8; 4 * hd * 4]; // compress_ratios[0] is 4
        synth::fill(
            &format!("{cmp}ape"),
            DType::F32,
            &[4, hd as u64],
            0,
            &mut ape,
        )
        .expect("ape");
        assert_eq!(ape, got.ape);
        let mut sinks = vec![0u8; h.heads as usize * 4];
        synth::fill(
            &format!("{pre}core_attention.attn_sink"),
            DType::F32,
            &[h.heads as u64],
            0,
            &mut sinks,
        )
        .expect("sinks");
        assert_eq!(sinks, got.sinks);
        assert_eq!(
            bytes_of(&bf16_of(
                &format!("{pre}vha_postmix_U"),
                &[h.heads as u64, synth::VHA_RANK]
            )),
            got.u
        );
        assert_eq!(
            bytes_of(&bf16_of(
                &format!("{pre}vha_postmix_V"),
                &[h.heads as u64, synth::VHA_RANK]
            )),
            got.v
        );
    }

    /// Mirrors `pack_test.zig:123  test "a slice's rows and inputs are where they say: o_proj's second half is not its first, nor q_up's rows 0 its later ones"`.
    #[test]
    fn a_slices_rows_and_inputs_are_where_they_say() {
        let x = written(&lane_small());
        let c = x.config().clone();
        let h = c.hca;
        let grouped = h.o_groups as usize * h.o_lora as usize;
        let pre = "model.layers.0.self_attn.";
        let second = slice(
            x.ck(),
            &format!("{pre}o_proj.weight"),
            0,
            c.hidden as usize,
            grouped / 2,
            grouped / 2,
        )
        .expect("second");
        let first = want(
            &format!("{pre}o_proj.weight"),
            c.hidden as usize,
            grouped,
            0,
            c.hidden as usize,
            0,
            grouped / 2,
        );
        assert_ne!(first.codes, second.codes); // a k0 left at 0 goes red here
        let rows = (h.heads / 2) as usize * h.head_dim as usize;
        let later = slice(
            x.ck(),
            &format!("{pre}linear_q_up_proj.weight"),
            rows,
            rows,
            0,
            h.q_lora as usize,
        )
        .expect("later");
        expect_fp8(
            &want(
                &format!("{pre}linear_q_up_proj.weight"),
                h.heads as usize * h.head_dim as usize,
                h.q_lora as usize,
                rows,
                rows,
                0,
                h.q_lora as usize,
            ),
            &later,
        );
        let at0 = want(
            &format!("{pre}linear_q_up_proj.weight"),
            h.heads as usize * h.head_dim as usize,
            h.q_lora as usize,
            0,
            rows,
            0,
            h.q_lora as usize,
        );
        assert_ne!(at0.codes, later.codes);
    }

    /// Mirrors `pack_test.zig:141  test "inputs off the lane's groups, a slice past the tensor and a tensor of another dtype are refused"`.
    #[test]
    fn inputs_off_groups_a_slice_past_the_tensor_and_a_dtype_mismatch_are_refused() {
        let x = written(&lane_small());
        let pre = "model.layers.0.self_attn.";
        assert_eq!(
            slice(
                x.ck(),
                &format!("{pre}o_proj.weight"),
                0,
                128,
                0,
                32
            ),
            Err(Error::LaneShape)
        );
        assert_eq!(
            slice(
                x.ck(),
                &format!("{pre}o_proj.weight"),
                0,
                128,
                32,
                64
            ),
            Err(Error::LaneShape)
        );
        assert_eq!(
            slice(
                x.ck(),
                &format!("{pre}o_proj.weight"),
                1,
                128,
                0,
                64
            ),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            slice(
                x.ck(),
                &format!("{pre}q_layernorm.weight"),
                0,
                1,
                0,
                64
            ),
            Err(Error::UnexpectedTensor)
        );
    }

    /// Mirrors `pack_test.zig:152  test "a DSA layer's attention packs as ernie5_5-layer-dsa uploads it: kv_b split by head into wk and wv in bf16"`.
    #[test]
    fn a_dsa_layers_attention_packs_as_the_layer_dsa_gate_uploads_it() {
        let x = written(&lane_small());
        let c = x.config().clone();
        let m = c.mla;
        let ix = c.index;
        let hidden = c.hidden as usize;
        let ql = m.q_lora as usize;
        let qh = (m.nope + m.rope) as usize;
        let wide = m.heads as usize * m.value as usize;
        let got = dsa(x.ck(), &c, 1).expect("dsa"); // compress_ratios[1] is -2
        let pre = "model.layers.1.self_attn.";
        let ixp = format!("{pre}core_attention.indexer.");
        expect_fp8(
            &want(
                &format!("{pre}q_a_proj.weight"),
                ql,
                hidden,
                0,
                ql,
                0,
                hidden,
            ),
            &got.q_a,
        );
        let kv_a_rows = (m.kv_lora + m.rope) as usize;
        expect_fp8(
            &want(
                &format!("{pre}kv_a_proj_with_mqa.weight"),
                kv_a_rows,
                hidden,
                0,
                kv_a_rows,
                0,
                hidden,
            ),
            &got.kv_a,
        );
        let qb_rows = m.heads as usize * qh;
        expect_fp8(
            &want(
                &format!("{pre}q_b_proj.weight"),
                qb_rows,
                ql,
                0,
                qb_rows,
                0,
                ql,
            ),
            &got.q_b,
        );
        expect_fp8(
            &want(
                &format!("{pre}gate_proj.weight"),
                wide,
                ql,
                0,
                wide,
                0,
                ql,
            ),
            &got.gate,
        );
        let ixq_rows = ix.heads as usize * ix.dim as usize;
        expect_fp8(
            &want(
                &format!("{ixp}wq_b.weight"),
                ixq_rows,
                ql,
                0,
                ixq_rows,
                0,
                ql,
            ),
            &got.ix_q,
        );
        for (i, half) in got.wo.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}o_proj.weight"),
                    hidden,
                    wide,
                    0,
                    hidden,
                    i * wide / 2,
                    wide / 2,
                ),
                half,
            );
        }
        let rq = (m.heads as usize / 2) * qh;
        for (i, r) in got.q_b_ranks.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}q_b_proj.weight"),
                    qb_rows,
                    ql,
                    i * rq,
                    rq,
                    0,
                    ql,
                ),
                r,
            );
        }
        for (i, r) in got.gate_ranks.iter().enumerate() {
            expect_fp8(
                &want(
                    &format!("{pre}gate_proj.weight"),
                    wide,
                    ql,
                    i * wide / 2,
                    wide / 2,
                    0,
                    ql,
                ),
                r,
            );
        }
        for (tail, n, field) in [
            ("wk.weight", ix.dim as usize, &got.ix_k),
            ("weights_proj.weight", ix.heads as usize, &got.ix_w),
        ] {
            let mut p = vec![0u16; fp8::padded(n) * hidden];
            let raw = bf16_of(&format!("{ixp}{tail}"), &[n as u64, hidden as u64]);
            qmmf::pack_bf16(&mut p, &raw, n, hidden);
            assert_eq!(&p, field);
        }
        assert_eq!(
            widened(&bf16_of(
                &format!("{pre}q_a_layernorm.weight"),
                &[ql as u64]
            )),
            got.q_norm
        );
        assert_eq!(
            widened(&bf16_of(
                &format!("{pre}kv_a_layernorm.weight"),
                &[m.kv_lora as u64]
            )),
            got.kv_norm
        );
        assert_eq!(
            widened(&bf16_of(
                &format!("{pre}core_attention.softmax_offset"),
                &[m.heads as u64]
            )),
            got.sinks
        );
        for (tail, field) in [("k_norm.weight", &got.k_w), ("k_norm.bias", &got.k_b)] {
            assert_eq!(
                &bytes_of(&bf16_of(&format!("{ixp}{tail}"), &[ix.dim as u64])),
                field
            );
        }
        assert_eq!(
            bytes_of(&bf16_of(
                &format!("{pre}vha_postmix_U"),
                &[m.heads as u64, synth::VHA_RANK]
            )),
            got.u
        );
        assert_eq!(
            bytes_of(&bf16_of(
                &format!("{pre}vha_postmix_V"),
                &[m.heads as u64, synth::VHA_RANK]
            )),
            got.v
        );
        // kv_b as the gate's Weights.make dequantizes it: e4m3 times the block's scale, to fp32, rounded to bf16
        let rows = m.heads as usize * (m.nope as usize + m.value as usize);
        let kl = m.kv_lora as usize;
        let mut codes = vec![0u8; rows * kl];
        synth::fill(
            &format!("{pre}kv_b_proj.weight"),
            DType::F8E4M3,
            &[rows as u64, kl as u64],
            0,
            &mut codes,
        )
        .expect("kv_b");
        let bc = kl.div_ceil(128);
        let mut inv_bytes = vec![0u8; rows.div_ceil(128) * bc * 4];
        synth::fill(
            &format!("{pre}kv_b_proj.weight_scale_inv"),
            DType::F32,
            &[rows.div_ceil(128) as u64, bc as u64],
            0,
            &mut inv_bytes,
        )
        .expect("kv_b scales");
        let inv: Vec<f32> = inv_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut wk = vec![0u16; m.heads as usize * m.nope as usize * kl];
        let mut wv = vec![0u16; wide * kl];
        for h in 0..m.heads as usize {
            for n in 0..(m.nope + m.value) as usize {
                for k in 0..kl {
                    let r = h * (m.nope as usize + m.value as usize) + n;
                    let v = bf16_round::bits(
                        (core_fp8::e4m3(codes[r * kl + k])
                            * f64::from(inv[(r / 128) * bc + k / 128]))
                            as f32,
                    );
                    if n < m.nope as usize {
                        wk[(h * m.nope as usize + n) * kl + k] = v;
                    } else {
                        wv[(h * m.value as usize + n - m.nope as usize) * kl + k] = v;
                    }
                }
            }
        }
        assert_eq!(wk, got.wk);
        assert_eq!(wv, got.wv);
    }

    fn f32_of(name: &str, dims: &[u64]) -> Vec<f32> {
        let mut n: usize = 1;
        for d in dims {
            n *= *d as usize;
        }
        let mut bytes = vec![0u8; n * 4];
        synth::fill(name, DType::F32, dims, 0, &mut bytes).expect("f32");
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// `[rows][cols]` read as its transpose `[cols][rows]`, as the mHC kernels
    /// take mapping_proj and hc_head_fn.
    fn transposed(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0f32; m.len()];
        for i in 0..rows {
            for j in 0..cols {
                out[j * rows + i] = m[i * cols + j];
            }
        }
        out
    }

    /// Mirrors `pack_test.zig:223  test "every layer dense: the config, the written folder and each layer's SiTU-GLU, down as two input halves"`.
    #[test]
    fn every_layer_dense_packs_each_layers_situ_glu_and_down_as_two_input_halves() {
        let mut edits = lane_small();
        edits.push(("first_k_dense_replace", Some("4")));
        let x = written(&edits);
        let c = x.config().clone();
        let hidden = c.hidden as usize;
        let inter = c.moe.dense_inter as usize;
        for l in 0..c.layers {
            assert!(c.is_dense(l));
        }
        for l in 0..c.layers {
            let got = dense(x.ck(), &c, l as usize).expect("dense");
            let pre = format!("model.layers.{l}.mlp.");
            expect_fp8(
                &want(
                    &format!("{pre}gate_proj.weight"),
                    inter,
                    hidden,
                    0,
                    inter,
                    0,
                    hidden,
                ),
                &got.gate,
            );
            expect_fp8(
                &want(
                    &format!("{pre}up_proj.weight"),
                    inter,
                    hidden,
                    0,
                    inter,
                    0,
                    hidden,
                ),
                &got.up,
            );
            for (i, half) in got.down.iter().enumerate() {
                expect_fp8(
                    &want(
                        &format!("{pre}down_proj.weight"),
                        hidden,
                        inter,
                        0,
                        hidden,
                        i * inter / 2,
                        inter / 2,
                    ),
                    half,
                );
            }
            for i in 0..2 {
                expect_fp8(
                    &want(
                        &format!("{pre}gate_proj.weight"),
                        inter,
                        hidden,
                        i * inter / 2,
                        inter / 2,
                        0,
                        hidden,
                    ),
                    &got.gate_ranks[i],
                );
                expect_fp8(
                    &want(
                        &format!("{pre}up_proj.weight"),
                        inter,
                        hidden,
                        i * inter / 2,
                        inter / 2,
                        0,
                        hidden,
                    ),
                    &got.up_ranks[i],
                );
            }
        }
    }

    /// Mirrors `pack_test.zig:249  test "a layer's two hyper connections: mapping_proj turned to [mixes][streams x hidden], the side's norm as stored"`.
    #[test]
    fn a_layers_two_hyper_connections_turn_mapping_proj_and_keep_the_sides_norm() {
        let x = written(&lane_small());
        let c = x.config().clone();
        let s = c.hc.streams as usize;
        let hidden = c.hidden as usize;
        let wide = s * hidden;
        let mixes = 2 * s + s * s;
        for (side, hc, norm) in [
            (
                Side::Attention,
                "self_attention_hyper_connection",
                "input_layernorm",
            ),
            (
                Side::Mlp,
                "mlp_hyper_connection",
                "post_attention_layernorm",
            ),
        ] {
            let got = hyper(x.ck(), &c, 2, side).expect("hyper");
            let pre = format!("model.layers.2.{hc}.");
            let raw = f32_of(
                &format!("{pre}mapping_proj.weight"),
                &[wide as u64, mixes as u64],
            );
            assert_eq!(transposed(&raw, wide, mixes), got.fnw);
            for (i, m) in ["pre", "post", "res"].into_iter().enumerate() {
                let v = f32_of(&format!("{pre}alpha_{m}"), &[1]);
                assert_eq!(v[0], got.scale[i]);
            }
            assert_eq!(
                f32_bytes(&f32_of(&format!("{pre}bias"), &[mixes as u64])),
                got.base
            );
            assert_eq!(
                bytes_of(&bf16_of(
                    &format!("model.layers.2.{norm}.weight"),
                    &[c.hidden as u64]
                )),
                got.norm
            );
            assert_eq!(0, got.fnb.len()); // only layer 0's attention side is a broadcast
        }
        // layer 0's attention side: fnb, the 4 stream blocks of the turned mapping added in fp32, s = 0 .. in order
        let h0 = hyper(x.ck(), &c, 0, Side::Attention).expect("hyper 0");
        let turned0 = transposed(
            &f32_of(
                "model.layers.0.self_attention_hyper_connection.mapping_proj.weight",
                &[wide as u64, mixes as u64],
            ),
            wide,
            mixes,
        );
        let mut fnb = vec![0f32; mixes * hidden];
        for m in 0..mixes {
            for d in 0..hidden {
                let mut acc: f32 = 0.0;
                for j in 0..s {
                    acc += turned0[m * wide + j * hidden + d];
                }
                fnb[m * hidden + d] = acc;
            }
        }
        assert_eq!(fnb, h0.fnb);
    }

    /// Mirrors `pack_test.zig:278  test "the model's ends: embedding and head as stored, the norm widened, MultiMax's bf16 pieces, the streams' fold"`.
    #[test]
    fn the_models_ends_embedding_head_norm_multimax_and_streams_fold() {
        let x = written(&lane_small());
        let c = x.config().clone();
        let s = c.hc.streams as usize;
        let hidden = c.hidden as usize;
        let got = ends(x.ck(), &c).expect("ends");
        assert_eq!(
            bytes_of(&bf16_of(
                "model.embed_tokens.weight",
                &[c.vocab as u64, c.hidden as u64]
            )),
            got.embed
        );
        assert_eq!(
            bytes_of(&bf16_of(
                "lm_head.weight",
                &[c.vocab as u64, c.hidden as u64]
            )),
            got.head
        );
        assert_eq!(
            widened(&bf16_of(
                "model.norm.weight",
                &[c.hidden as u64]
            )),
            got.norm
        );
        let ranges = bf16_of(
            "model.lm_head.multimax_ranges",
            &[synth::MULTIMAX_PIECES],
        );
        let ts = bf16_of("model.lm_head.multimax_ts", &[synth::MULTIMAX_PIECES]);
        assert_eq!(ranges.as_slice(), got.ranges.as_slice());
        assert_eq!(ts.as_slice(), got.ts.as_slice());
        let fold = "model.mhc_contract.hc_head_";
        assert_eq!(
            transposed(
                &f32_of(
                    &format!("{fold}fn"),
                    &[(s * hidden) as u64, s as u64]
                ),
                s * hidden,
                s
            ),
            got.fold_fnw
        );
        assert_eq!(
            f32_bytes(&f32_of(&format!("{fold}base"), &[s as u64])),
            got.fold_base
        );
        assert_eq!(
            f32_of(&format!("{fold}scale"), &[1])[0],
            got.fold_scale
        );
    }

    /// Mirrors `pack_test.zig:298  test "scale tiles follow row0 and k0 into a second 128-wide block, in every layer whose two blocks differ"`.
    #[test]
    fn scale_tiles_follow_origins_into_a_second_128_wide_block() {
        let x = written(&lane_small());
        let mut seen = [0usize; 2]; // rows, inputs
        for l in 0..x.config().layers {
            for (tail, which) in [("gate_proj", 0usize), ("o_proj", 1usize)] {
                let name = format!("model.layers.{l}.self_attn.{tail}.weight");
                let (rows, cols) = {
                    let t = x.ck().get(&name).expect("tensor");
                    (t.shape[0], t.shape[1])
                };
                let br = rows.div_ceil(128);
                let bc = cols.div_ceil(128);
                let inv = f32_of(
                    &format!("{name}_scale_inv"),
                    &[br as u64, bc as u64],
                );
                // the fill gives each block one of two scales, and equal blocks would hide an offset
                if inv[0] != inv[if which == 0 { bc } else { 1 }] {
                    seen[which] += 1;
                    let r0 = if which == 0 { 128 } else { 0 };
                    let k0 = if which == 1 { 128 } else { 0 };
                    let n = rows - r0;
                    let k = cols - k0;
                    expect_fp8(
                        &want(&name, rows, cols, r0, n, k0, k),
                        &slice(x.ck(), &name, r0, n, k0, k).expect("slice"),
                    );
                }
            }
        }
        assert!(
            seen[0] > 0 && seen[1] > 0,
            "seen rows={} inputs={}",
            seen[0],
            seen[1]
        );
    }
}
