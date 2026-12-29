//! ModelOpt NVFP4 (e2m1 codes, block-16 e4m3 scales, f32 weight_scale_2)
//! detection and strip decode for DFlash2.
//!
//! Port of `zig/src/families/inkling2/nvfp4_dense.zig` (335 lines).
//! The family crate has no dependency on `tensorfold-core` or
//! `tensorfold-safetensors`; the small dtype/safetensors-header helpers here
//! are local pure ports of the parts this module reads. EXL3 embed decoding
//! carries the local f16-value helpers (f16 is unstable in Rust here).
//!
//! Skipped upstream test: `detectTargetFormat` needs `fp8_dense.zig`'s target
//! format walk, which is not ported in this crate slice. The live-artifact
//! test skips when `TF_TEST_NVFP4_MODEL` is unset, as upstream.

use crate::bf16_round;
use crate::dflash2_plan;
use crate::experts_plan;
use std::collections::BTreeMap;

/// Inputs one e4m3 local scale covers in ModelOpt NVFP4.
pub const GROUP: usize = 16;

/// Exact f64 values of the 16 e2m1 4-bit codes matching `core/quant/nvfp4.e2m1`.
pub const E2M1_F64: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The tensor dtypes this module checks (the safetensors names it reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U8,
    F32,
    F8E4M3,
    BF16,
    I16,
    F16,
    I32,
}

impl DType {
    /// Upstream: `st.DType.parse` for the names this module reads.
    pub fn parse(name: &str) -> Option<DType> {
        match name {
            "U8" => Some(DType::U8),
            "F32" => Some(DType::F32),
            "F8_E4M3" => Some(DType::F8E4M3),
            "BF16" => Some(DType::BF16),
            "I16" => Some(DType::I16),
            "F16" => Some(DType::F16),
            "I32" => Some(DType::I32),
            _ => None,
        }
    }
}

/// Why an NVFP4 or EXL3 tensor/header was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnexpectedDFlash2Tensor,
    InvalidHeader,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnexpectedDFlash2Tensor => "UnexpectedDFlash2Tensor",
            Error::InvalidHeader => "InvalidHeader",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

/// Validates a ModelOpt NVFP4 global scale scalar (F32 shape [] or [1],
/// positive finite) and returns its value.
///
/// Upstream: `nvfp4_dense.zig:17  pub fn validateGlobalScalar`.
pub fn validate_global_scalar(dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<f32, Error> {
    if dtype != DType::F32 || bytes.len() != 4 {
        return Err(Error::UnexpectedTensor);
    }
    if !(shape.is_empty() || (shape.len() == 1 && shape[0] == 1)) {
        return Err(Error::UnexpectedTensor);
    }
    let g = f32::from_le_bytes(bytes[0..4].try_into().expect("4 bytes"));
    if !g.is_finite() || g <= 0.0 {
        return Err(Error::UnexpectedTensor);
    }
    Ok(g)
}

/// Validates NVFP4 weight [n, k/2] U8, scale [n, k/16] F8_E4M3, and global F32
/// scalar against logical [n, k].
///
/// Upstream: `nvfp4_dense.zig:26  pub fn validateMeta`.
#[allow(clippy::too_many_arguments)]
pub fn validate_meta(
    weight_dtype: DType,
    weight_shape: &[usize],
    weight_bytes: usize,
    scale_dtype: DType,
    scale_shape: &[usize],
    scale_bytes: usize,
    global_dtype: DType,
    global_shape: &[usize],
    global_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<f32, Error> {
    if n == 0 || k == 0 || k % GROUP != 0 {
        return Err(Error::UnexpectedTensor);
    }
    if weight_dtype != DType::U8
        || weight_shape.len() != 2
        || weight_shape[0] != n
        || weight_shape[1] != k / 2
    {
        return Err(Error::UnexpectedTensor);
    }
    if weight_bytes != n * (k / 2) {
        return Err(Error::UnexpectedTensor);
    }
    if scale_dtype != DType::F8E4M3
        || scale_shape.len() != 2
        || scale_shape[0] != n
        || scale_shape[1] != k / GROUP
    {
        return Err(Error::UnexpectedTensor);
    }
    if scale_bytes != n * (k / GROUP) {
        return Err(Error::UnexpectedTensor);
    }
    validate_global_scalar(global_dtype, global_shape, global_bytes)
}

/// Decodes `row_count` contiguous NVFP4 rows into BF16 using exact
/// `core/quant/nvfp4.zig` `e2m1 * e4m3 * global` math.
///
/// Upstream: `nvfp4_dense.zig:50  pub fn decodeStripBf16`.
pub fn decode_strip_bf16(
    src_u8: &[u8],
    scale_e4m3: &[u8],
    row_count: usize,
    k: usize,
    global: f32,
    dst_bf16: &mut [u16],
) {
    assert!(k > 0 && k % GROUP == 0);
    let row_bytes = k / 2;
    let ng = k / GROUP;
    assert!(src_u8.len() == row_count * row_bytes);
    assert!(scale_e4m3.len() == row_count * ng);
    assert!(dst_bf16.len() == row_count * k);
    let g_f64 = f64::from(global);
    for r in 0..row_count {
        let codes = &src_u8[r * row_bytes..][..row_bytes];
        let scales = &scale_e4m3[r * ng..][..ng];
        let out = &mut dst_bf16[r * k..][..k];
        for (g, &scale) in scales.iter().enumerate().take(ng) {
            let sc_f64 = f64::from(experts_plan::e4m3(scale));
            let cbase = g * 8;
            let obase = g * GROUP;
            for bi in 0..8 {
                let byte = codes[cbase + bi];
                let v0 = ((E2M1_F64[(byte & 0xF) as usize] * sc_f64) * g_f64) as f32;
                let v1 = ((E2M1_F64[(byte >> 4) as usize] * sc_f64) * g_f64) as f32;
                out[obase + bi * 2] = bf16_round::bits(v0);
                out[obase + bi * 2 + 1] = bf16_round::bits(v1);
            }
        }
    }
}

/// Quantizes `live` (<= 32) BF16 rows into 4-bit g64 tile order [ng][32][8]
/// words and interleaved [ng][n_pad][2] sb.
///
/// Upstream: `nvfp4_dense.zig:85  pub fn packTile4Rows`.
#[allow(clippy::too_many_arguments)]
pub fn pack_tile4_rows(
    live_rows: &[u16],
    live: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: &mut [u16],
    tile_words: &mut [u32],
    tile_scales: &mut [u16],
    tile_biases: &mut [u16],
    out_tiled: &mut [u32],
    out_sb: &mut [u16],
) {
    let ng = k / dflash2_plan::Q8_GROUP;
    let wp = dflash2_plan::Q8_GROUP / 8;
    let row_words = k / 8;
    let n0 = tile * 32;
    let tile_in: &[u16] = if live == 32 {
        &live_rows[..32 * k]
    } else {
        tile_src[..live * k].copy_from_slice(&live_rows[..live * k]);
        tile_src[live * k..32 * k].fill(0);
        &tile_src[..32 * k]
    };
    dflash2_plan::quantize4(tile_in, 32, k, tile_words, tile_scales, tile_biases);
    for g in 0..ng {
        for col in 0..32 {
            out_tiled[(g * 32 + col) * wp..][..wp]
                .copy_from_slice(&tile_words[col * row_words + g * wp..][..wp]);
            let sb = (g * n_pad + n0 + col) * 2;
            out_sb[sb] = tile_scales[col * ng + g];
            out_sb[sb + 1] = tile_biases[col * ng + g];
        }
    }
}

/// Whether `name` is one of the 37 div128 DFlash2 linear weights quantized in
/// ModelOpt NVFP4 checkpoints.
///
/// Upstream: `nvfp4_dense.zig:117  pub fn isDFlash2QuantLinearName`.
pub fn is_dflash2_quant_linear_name(name: &str) -> bool {
    if name == "fc.weight" || name == "candidate_selector.hidden_projection.weight" {
        return true;
    }
    if !name.starts_with("layers.") {
        return false;
    }
    for suffix in [
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    ] {
        if name.ends_with(suffix) {
            return true;
        }
    }
    false
}

/// The linear-name predicate of `fp8_dense.zig` (adds the conv
/// kernel-projection weights; used for weight_scale pairing).
fn is_dflash2_linear_name(name: &str) -> bool {
    if name == "fc.weight" || name == "candidate_selector.hidden_projection.weight" {
        return true;
    }
    if !name.starts_with("layers.") {
        return false;
    }
    for suffix in [
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
        ".attention_conv.kernel_projection.weight",
        ".mlp_conv.kernel_projection.weight",
    ] {
        if name.ends_with(suffix) {
            return true;
        }
    }
    false
}

/// Whether `name` is the paired `weight_scale` tensor of a DFlash2 linear
/// projection.
///
/// Upstream: `nvfp4_dense.zig:136  pub fn isDFlash2Nvfp4ScaleName`.
pub fn is_dflash2_nvfp4_scale_name(name: &str) -> bool {
    let tail = ".weight_scale";
    let Some(prefix) = name.strip_suffix(tail) else {
        return false;
    };
    let wname = format!("{prefix}.weight");
    is_dflash2_linear_name(&wname)
}

/// `Checkpoint.addFileSplit` predicate deferring NVFP4 linear codes and block
/// scales so neither stays resident in Metal.
///
/// Upstream: `nvfp4_dense.zig:145  pub fn deferDFlash2Nvfp4`.
pub fn defer_dflash2_nvfp4(name: &str, rank: usize) -> bool {
    rank == 2 && (is_dflash2_quant_linear_name(name) || is_dflash2_nvfp4_scale_name(name))
}

/// Upstream: `nvfp4_dense.zig:149  pub const DFlash2Nvfp4Header`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DFlash2Nvfp4Header {
    pub nvfp4_count: usize,
    pub bf16_linear_count: usize,
    pub any_nvfp4: bool,
    pub all_quant_linears_nvfp4: bool,
}

/// One safetensors header entry, as detection reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeaderEntry {
    pub dtype: DType,
    pub rank: usize,
    pub shape: Vec<usize>,
    pub begin: u64,
    pub end: u64,
}

fn is_scalar_f32_entry(entry: &HeaderEntry) -> bool {
    entry.dtype == DType::F32
        && (entry.rank == 0 || (entry.rank == 1 && entry.shape[0] == 1))
        && (entry.end - entry.begin) as usize == 4
}

/// Parses a safetensors file's JSON header into entries (metadata skipped).
fn parse_header_bytes(bytes: &[u8]) -> Result<BTreeMap<String, HeaderEntry>, Error> {
    if bytes.len() < 8 {
        return Err(Error::InvalidHeader);
    }
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")) as usize;
    let end = 8usize.checked_add(hlen).ok_or(Error::InvalidHeader)?;
    if end > bytes.len() {
        return Err(Error::InvalidHeader);
    }
    let doc: serde_json::Value =
        serde_json::from_slice(&bytes[8..end]).map_err(|_| Error::InvalidHeader)?;
    let obj = doc.as_object().ok_or(Error::InvalidHeader)?;
    let mut out = BTreeMap::new();
    for (key, v) in obj {
        if key == "__metadata__" {
            continue;
        }
        let e = v.as_object().ok_or(Error::InvalidHeader)?;
        let dtype = e
            .get("dtype")
            .and_then(|d| d.as_str())
            .and_then(DType::parse)
            .ok_or(Error::InvalidHeader)?;
        let shape_val = e
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or(Error::InvalidHeader)?;
        let mut shape = Vec::with_capacity(shape_val.len());
        for d in shape_val {
            shape.push(d.as_u64().ok_or(Error::InvalidHeader)? as usize);
        }
        let offs = e
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .ok_or(Error::InvalidHeader)?;
        if offs.len() != 2 {
            return Err(Error::InvalidHeader);
        }
        let begin = offs[0].as_u64().ok_or(Error::InvalidHeader)?;
        let end = offs[1].as_u64().ok_or(Error::InvalidHeader)?;
        let rank = shape.len();
        out.insert(
            key.clone(),
            HeaderEntry {
                dtype,
                rank,
                shape,
                begin,
                end,
            },
        );
    }
    Ok(out)
}

/// Inspects parsed safetensors entries to auto-detect and validate ModelOpt
/// NVFP4 linear triplets.
///
/// Upstream: `nvfp4_dense.zig:161  pub fn detectDFlash2Nvfp4Header` (entries
/// half).
pub fn detect_dflash2_nvfp4_entries(
    entries: &BTreeMap<String, HeaderEntry>,
) -> Result<DFlash2Nvfp4Header, Error> {
    let mut nvfp4_count = 0usize;
    let mut bf16_count = 0usize;
    for (key, e) in entries {
        if !is_dflash2_linear_name(key) {
            continue;
        }
        if e.dtype == DType::U8 {
            if !key.ends_with(".weight") || e.rank != 2 {
                return Err(Error::UnexpectedDFlash2Tensor);
            }
            let n = e.shape[0];
            let k = e.shape[1] * 2;
            if n == 0 || k == 0 || k % GROUP != 0 || (e.end - e.begin) as usize != n * (k / 2) {
                return Err(Error::UnexpectedDFlash2Tensor);
            }
            let prefix = key
                .strip_suffix(".weight")
                .ok_or(Error::UnexpectedDFlash2Tensor)?;
            let sname = format!("{prefix}.weight_scale");
            let gname = format!("{prefix}.weight_scale_2");
            let se = entries.get(&sname).ok_or(Error::UnexpectedDFlash2Tensor)?;
            let ge = entries.get(&gname).ok_or(Error::UnexpectedDFlash2Tensor)?;
            if se.dtype != DType::F8E4M3
                || se.rank != 2
                || se.shape[0] != n
                || se.shape[1] != k / GROUP
            {
                return Err(Error::UnexpectedDFlash2Tensor);
            }
            if (se.end - se.begin) as usize != n * (k / GROUP) || !is_scalar_f32_entry(ge) {
                return Err(Error::UnexpectedDFlash2Tensor);
            }
            nvfp4_count += 1;
        } else if is_dflash2_quant_linear_name(key) && e.dtype == DType::BF16 {
            bf16_count += 1;
        }
    }
    Ok(DFlash2Nvfp4Header {
        nvfp4_count,
        bf16_linear_count: bf16_count,
        any_nvfp4: nvfp4_count > 0,
        all_quant_linears_nvfp4: nvfp4_count > 0 && bf16_count == 0,
    })
}

/// Inspects a DFlash2 safetensors header file to auto-detect and validate
/// ModelOpt NVFP4 linear triplets.
///
/// Upstream: `nvfp4_dense.zig:161  pub fn detectDFlash2Nvfp4Header`.
pub fn detect_dflash2_nvfp4_header(path: &std::path::Path) -> Result<DFlash2Nvfp4Header, Error> {
    let bytes = std::fs::read(path).map_err(|_| Error::Io)?;
    let entries = parse_header_bytes(&bytes)?;
    detect_dflash2_nvfp4_entries(&entries)
}

/// Selects DFlash2 linear bit width (4, 8, or null BF16); NVFP4 drafters default
/// to 4-bit unless Q4=0 or Q8=1.
///
/// Upstream: `nvfp4_dense.zig:203  pub fn selectDFlash2Bits`.
pub fn select_dflash2_bits(is_nvfp4: bool, q4_env: Option<u32>, q8_env: Option<u32>) -> Option<u8> {
    if let Some(v) = q4_env {
        if v != 0 {
            return Some(4);
        }
    }
    if let Some(v) = q8_env {
        if v != 0 {
            return Some(8);
        }
    }
    if is_nvfp4 {
        if let Some(v) = q4_env {
            if v == 0 {
                return None;
            }
        }
        return Some(4);
    }
    None
}

/// Upstream: `nvfp4_dense.zig:213  pub const EmbedQuantKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedQuantKind {
    Nvfp4,
    Exl3,
}

/// Upstream: `nvfp4_dense.zig:214  pub const CodebookMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodebookMode {
    Bf16,
    Fp8,
    Nvfp4,
}

/// Upstream: `nvfp4_dense.zig:216  pub const Exl3EmbedMeta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exl3EmbedMeta {
    pub halves: u32,
    pub codebook: u32,
}

/// The EXL3 codebooks `validateExl3EmbedMeta` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl3Codebook {
    Inst3,
    Mcg,
    Mul1,
}

/// Validates row-local EXL3 embed tensors: trellis [vocab/16, hidden/16, 16*K]
/// I16, svh [hidden] F16, suh [vocab] F16.
///
/// Upstream: `nvfp4_dense.zig:222  pub fn validateExl3EmbedMeta`.
#[allow(clippy::too_many_arguments)]
pub fn validate_exl3_embed_meta(
    trellis_dtype: DType,
    trellis_shape: &[usize],
    trellis_bytes: usize,
    svh_dtype: DType,
    svh_shape: &[usize],
    svh_bytes: usize,
    suh_dtype: DType,
    suh_shape: &[usize],
    suh_bytes: usize,
    vocab: usize,
    hidden: usize,
    codebook: Exl3Codebook,
) -> Result<Exl3EmbedMeta, Error> {
    if vocab == 0 || hidden == 0 || vocab % 16 != 0 || hidden % 128 != 0 {
        return Err(Error::UnexpectedTensor);
    }
    if trellis_dtype != DType::I16 || trellis_shape.len() != 3 {
        return Err(Error::UnexpectedTensor);
    }
    let tr = vocab / 16;
    let tc = hidden / 16;
    let tile_words = trellis_shape[2];
    if trellis_shape[0] != tr || trellis_shape[1] != tc || tile_words == 0 || tile_words % 8 != 0 {
        return Err(Error::UnexpectedTensor);
    }
    let halves = tile_words / 8;
    if !(4..=12).contains(&halves) || (halves % 2 != 0 && codebook != Exl3Codebook::Mul1) {
        return Err(Error::UnexpectedTensor);
    }
    if trellis_bytes != tr * tc * tile_words * 2 {
        return Err(Error::UnexpectedTensor);
    }
    if svh_dtype != DType::F16
        || svh_shape.len() != 1
        || svh_shape[0] != hidden
        || svh_bytes != hidden * 2
    {
        return Err(Error::UnexpectedTensor);
    }
    if suh_dtype != DType::F16
        || suh_shape.len() != 1
        || suh_shape[0] != vocab
        || suh_bytes != vocab * 2
    {
        return Err(Error::UnexpectedTensor);
    }
    let cb_id: u32 = match codebook {
        Exl3Codebook::Inst3 => 0,
        Exl3Codebook::Mcg => 1,
        Exl3Codebook::Mul1 => 2,
    };
    Ok(Exl3EmbedMeta {
        halves: halves as u32,
        codebook: cb_id,
    })
}

/// Decodes one ModelOpt NVFP4 row [k] into f32 matching Metal kernel order
/// (e2m1 * e4m3) * global.
///
/// Upstream: `nvfp4_dense.zig:259  pub fn decodeNvfp4RowF32`.
pub fn decode_nvfp4_row_f32(codes: &[u8], scales: &[u8], global: f32, k: usize, out: &mut [f32]) {
    assert!(k > 0 && k % GROUP == 0 && codes.len() == k / 2 && scales.len() == k / GROUP);
    assert!(out.len() == k);
    for (g, &scale) in scales.iter().enumerate().take(k / GROUP) {
        let sc = experts_plan::e4m3(scale);
        let cbase = g * 8;
        let obase = g * GROUP;
        for bi in 0..8 {
            let byte = codes[cbase + bi];
            out[obase + bi * 2] = ((E2M1_F64[(byte & 0xF) as usize] as f32) * sc) * global;
            out[obase + bi * 2 + 1] = ((E2M1_F64[(byte >> 4) as usize] as f32) * sc) * global;
        }
    }
}

const EXL3_INST3_MUL: u32 = 89_226_354;
const EXL3_INST3_ADD: u32 = 64_248_484;
const EXL3_MCG_MUL: u32 = 0xCBAC_1FED;
const EXL3_MUL1_MUL: u32 = 0x83DC_D12D;
const EXL3_MASK: u32 = 0x8FFF_8FFF;
const EXL3_FLIP: u32 = 0x3B60_3B60;
const EXL3_MUL1_SCALE_BITS: u16 = 0x1EEE;
const EXL3_MUL1_BIAS_BITS: u16 = 0xC931;

fn f64_of_f16_bits(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as f64 / 1024.0;
    if exp == 0 {
        sign * frac * 2.0_f64.powi(-14)
    } else if exp == 31 && frac != 0.0 {
        f64::NAN
    } else if exp == 31 {
        f64::INFINITY.copysign(sign)
    } else {
        sign * (frac + 1.0) * 2.0_f64.powi(exp - 15)
    }
}

fn f64_of_f16_rounded(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let sign = if v.is_sign_negative() { 0x8000u32 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 {
        return (sign | 0x7C00) as u16;
    }
    if a < 6.1035156e-5 {
        let scaled = (a * (1.0 / 5.960464477539063e-8)).round();
        return (sign | (scaled as u32).min(0x03FF)) as u16;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac: u32 = ((bits >> 29) & 0x007F_FFFF) as u32;
    let mut h_exp = ((exp + 15) as u32) << 10;
    let mut h_frac: u32 = frac >> 13;
    let rem: u32 = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && h_frac & 1 == 1) {
        h_frac += 1;
        if h_frac > 0x3FF {
            h_frac = 0;
            h_exp += 1 << 10;
        }
    }
    (sign | h_exp | h_frac) as u16
}

fn exl3_codebook_value_f32(codebook: Exl3Codebook, state: u16) -> f32 {
    let s = u64::from(state);
    let x: u32 = match codebook {
        Exl3Codebook::Mul1 => s.wrapping_mul(u64::from(EXL3_MUL1_MUL)) as u32,
        Exl3Codebook::Mcg => s.wrapping_mul(u64::from(EXL3_MCG_MUL)) as u32,
        Exl3Codebook::Inst3 => s
            .wrapping_mul(u64::from(EXL3_INST3_MUL))
            .wrapping_add(u64::from(EXL3_INST3_ADD)) as u32,
    };
    let v: f64 = if codebook == Exl3Codebook::Mul1 {
        let h =
            (1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)) as f64;
        h * f64_of_f16_bits(EXL3_MUL1_SCALE_BITS) + f64_of_f16_bits(EXL3_MUL1_BIAS_BITS)
    } else {
        let masked = (x & EXL3_MASK) ^ EXL3_FLIP;
        let lo = f64_of_f16_bits((masked & 0xFFFF) as u16);
        let hi = f64_of_f16_bits((masked >> 16) as u16);
        lo + hi
    };
    f64_of_f16_bits(f64_of_f16_rounded(v)) as f32
}

fn exl3_stream_ends(halves: u16, ends: &mut [u32; 256]) {
    if halves % 2 == 0 {
        for (p1, end) in ends.iter_mut().enumerate() {
            *end = ((p1 + 1) * halves as usize / 2) as u32;
        }
    } else {
        let ka = u32::from(halves - 1) / 2;
        for (p1, end) in ends.iter_mut().enumerate() {
            let p1 = p1 as u32;
            *end = ((p1 + 1) * (2 * ka + 1) - ((p1 + 1) % 2)) / 2;
        }
    }
}

/// Decodes one row `tok` of a row-local EXL3 embedding table
/// [vocab/16, hidden/16, 8*halves] into f32.
///
/// Upstream: `nvfp4_dense.zig:274  pub fn decodeExl3EmbedRowF32`. The f16
/// slices become f32 values (already exact f16 values).
#[allow(clippy::too_many_arguments)]
pub fn decode_exl3_embed_row_f32(
    w_halves: u16,
    codebook: Exl3Codebook,
    trellis: &[i16],
    hidden: usize,
    svh: &[f32],
    suh_tok: f32,
    tok: usize,
    out: &mut [f32],
) {
    assert!(hidden > 0 && hidden % 128 == 0 && svh.len() == hidden && out.len() == hidden);
    let tc_total = hidden / 16;
    let words = w_halves as usize * 8;
    let ring: u32 = u32::from(128 * w_halves);
    let nw: u32 = u32::from(4 * w_halves);
    let tr = tok / 16;
    let r: u32 = (tok % 16) as u32;
    let mut ends = [0u32; 256];
    exl3_stream_ends(w_halves, &mut ends);
    for tc in 0..tc_total {
        let tile = &trellis[(tr * tc_total + tc) * words..][..words];
        for ci in 0..16usize {
            let c = ci as u32;
            let l = ((c & 7) << 2) | ((r >> 1) & 3);
            let e = ((c >> 3) << 2) | ((r >> 3) << 1) | (r & 1);
            let p = (l << 3) | e;
            let start = (ends[p as usize] + ring - 16) % ring;
            let wi = start / 32;
            let off = start % 32;
            let next = if wi + 1 == nw { 0 } else { wi + 1 };
            let w0: u32 = u32::from(tile[2 * wi as usize] as u16)
                | (u32::from(tile[2 * wi as usize + 1] as u16) << 16);
            let w1: u32 = u32::from(tile[2 * next as usize] as u16)
                | (u32::from(tile[2 * next as usize + 1] as u16) << 16);
            let shifted: u32 = if off == 0 {
                w0 >> 16
            } else if off <= 16 {
                (w0 << off) >> 16
            } else {
                ((w0 << off) | (w1 >> (32 - off))) >> 16
            };
            let state = shifted as u16;
            out[tc * 16 + ci] = exl3_codebook_value_f32(codebook, state);
        }
    }
    let inv_sqrt128: f32 = 0.088_388_346;
    let su_f = suh_tok;
    let mut b = 0usize;
    while b < hidden {
        let mut step = 1usize;
        while step < 128 {
            let mut i = 0usize;
            while i < 128 {
                for j in 0..step {
                    let u = out[b + i + j];
                    let v = out[b + i + j + step];
                    out[b + i + j] = u + v;
                    out[b + i + j + step] = u - v;
                }
                i += step * 2;
            }
            step <<= 1;
        }
        for j in 0..128 {
            out[b + j] = ((out[b + j] * inv_sqrt128) * svh[b + j]) * su_f;
        }
        b += 128;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16_round;
    use crate::q8_pack;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn ref_nvfp4_bf16(
        codes: &[u8],
        scales: &[u8],
        global: f32,
        n: usize,
        k: usize,
        out: &mut [u16],
    ) {
        let g = f64::from(global);
        let ng = k / GROUP;
        for r in 0..n {
            for c in 0..ng {
                let sc = f64::from(experts_plan::e4m3(scales[r * ng + c]));
                for bi in 0..8 {
                    let byte = codes[r * (k / 2) + c * 8 + bi];
                    let v0 = ((E2M1_F64[(byte & 0xF) as usize] * sc) * g) as f32;
                    let v1 = ((E2M1_F64[(byte >> 4) as usize] * sc) * g) as f32;
                    out[r * k + c * GROUP + bi * 2] = bf16_round::bits(v0);
                    out[r * k + c * GROUP + bi * 2 + 1] = bf16_round::bits(v1);
                }
            }
        }
    }

    #[test]
    fn e2m1_f64_table_matches_core_quant_nvfp4_e2m1_across_all_16_nibble_codes() {
        // Upstream nvfp4_dense_test.zig:34
        let want = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (i, (&got, &w)) in E2M1_F64.iter().zip(want.iter()).enumerate() {
            assert_eq!(got, w, "code {i}");
            if i >= 8 {
                assert!(got.is_sign_negative());
            }
        }
    }

    #[test]
    fn decode_strip_bf16_matches_core_quant_nvfp4_reference_bit_for_bit_across_strips_and_subnormal_scales()
     {
        // Upstream nvfp4_dense_test.zig:41
        let n: usize = 195;
        let k: usize = 160;
        let ng = k / GROUP;
        let mut codes = vec![0u8; n * (k / 2)];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = (i as u8).wrapping_mul(73).wrapping_add(29);
        }
        let mut scales = vec![0u8; n * ng];
        for (i, s) in scales.iter_mut().enumerate() {
            let raw = ((i as u8).wrapping_mul(37).wrapping_add(1)) & 0x7F;
            *s = if raw == 0x7F { 0x7E } else { raw };
        }
        for global in [0.00018310547f32, 0.25, 1.375, 0.0000123456] {
            let mut r0 = 0usize;
            while r0 < n {
                let rows = 128.min(n - r0);
                let mut ref_bf16 = vec![0u16; rows * k];
                let mut got_bf16 = vec![0u16; rows * k];
                ref_nvfp4_bf16(
                    &codes[r0 * (k / 2)..][..rows * (k / 2)],
                    &scales[r0 * ng..][..rows * ng],
                    global,
                    rows,
                    k,
                    &mut ref_bf16,
                );
                decode_strip_bf16(
                    &codes[r0 * (k / 2)..][..rows * (k / 2)],
                    &scales[r0 * ng..][..rows * ng],
                    rows,
                    k,
                    global,
                    &mut got_bf16,
                );
                assert_eq!(ref_bf16, got_bf16);
                r0 += rows;
            }
        }
    }

    #[test]
    fn validate_meta_accepts_f32_empty_and_single_global_scalars_and_rejects_malformed_nvfp4_metadata()
     {
        // Upstream nvfp4_dense_test.zig:78
        let g_ok = 0.0025f32.to_le_bytes();
        let g_zero = 0.0f32.to_le_bytes();
        let g_neg = (-0.5f32).to_le_bytes();
        let g_nan = f32::NAN.to_le_bytes();
        assert_eq!(
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[],
                &g_ok,
                64,
                128
            ),
            Ok(0.0025)
        );
        assert_eq!(
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[1],
                &g_ok,
                64,
                128
            ),
            Ok(0.0025)
        );
        let bad = [
            validate_meta(
                DType::BF16,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[1],
                &g_ok,
                64,
                128,
            ),
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::U8,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[1],
                &g_ok,
                64,
                128,
            ),
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 4],
                64 * 4,
                DType::F32,
                &[1],
                &g_ok,
                64,
                128,
            ),
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[2],
                &g_ok,
                64,
                128,
            ),
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[1],
                &g_zero,
                64,
                128,
            ),
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[1],
                &g_neg,
                64,
                128,
            ),
            validate_meta(
                DType::U8,
                &[64, 64],
                64 * 64,
                DType::F8E4M3,
                &[64, 8],
                64 * 8,
                DType::F32,
                &[1],
                &g_nan,
                64,
                128,
            ),
        ];
        for r in bad {
            assert_eq!(r, Err(Error::UnexpectedTensor));
        }
    }

    #[test]
    fn streaming_nvfp4_strip_decode_into_q4_and_q8_tiles_matches_full_nvfp4_reference_bit_for_bit()
    {
        // Upstream nvfp4_dense_test.zig:100
        let n: usize = 160;
        let k: usize = 192;
        let tiles = n / 32;
        let ng4 = k / dflash2_plan::Q8_GROUP;
        let ng16 = k / GROUP;
        let mut codes = vec![0u8; n * (k / 2)];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = (i as u8).wrapping_mul(61).wrapping_add(11);
        }
        let mut scales = vec![0u8; n * ng16];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = (0x20 + (i % 0x38)) as u8;
        }
        let global: f32 = 0.00125;
        let mut full_bf16 = vec![0u16; n * k];
        ref_nvfp4_bf16(&codes, &scales, global, n, k, &mut full_bf16);

        let mut ref_w4 = vec![0u32; tiles * ng4 * 256];
        let mut ref_sb4 = vec![0u16; n * ng4 * 2];
        let mut got_w4 = vec![0u32; tiles * ng4 * 256];
        let mut got_sb4 = vec![0u16; n * ng4 * 2];
        let mut ref_w8 = vec![0u32; tiles * 32 * (k / 4)];
        let mut ref_sb8 = vec![0u16; n * ng4 * 2];
        let mut got_w8 = vec![0u32; tiles * 32 * (k / 4)];
        let mut got_sb8 = vec![0u16; n * ng4 * 2];
        let mut ts = vec![0u16; 32 * k];
        let mut tw4 = vec![0u32; 32 * (k / 8)];
        let mut tw8 = vec![0u32; 32 * (k / 4)];
        let mut tsc = vec![0u16; 32 * ng4];
        let mut tb = vec![0u16; 32 * ng4];
        for tile in 0..tiles {
            dflash2_plan::pack_tile4(
                &full_bf16,
                n,
                n,
                k,
                tile,
                &mut ts,
                &mut tw4,
                &mut tsc,
                &mut tb,
                &mut ref_w4[tile * ng4 * 256..][..ng4 * 256],
                &mut ref_sb4,
            );
            q8_pack::pack_tile_reg8(
                &full_bf16,
                n,
                n,
                k,
                tile,
                &mut ts,
                &mut tw8,
                &mut tsc,
                &mut tb,
                &mut ref_w8,
                &mut ref_sb8,
            )
            .unwrap();
        }
        let mut strip_bf16 = vec![0u16; 128 * k];
        let mut r0 = 0usize;
        while r0 < n {
            let rows = 128.min(n - r0);
            decode_strip_bf16(
                &codes[r0 * (k / 2)..][..rows * (k / 2)],
                &scales[r0 * ng16..][..rows * ng16],
                rows,
                k,
                global,
                &mut strip_bf16[..rows * k],
            );
            let mut dr = 0usize;
            while dr < rows {
                let tile = (r0 + dr) / 32;
                let slice = &strip_bf16[dr * k..][..32 * k];
                pack_tile4_rows(
                    slice,
                    32,
                    n,
                    k,
                    tile,
                    &mut ts,
                    &mut tw4,
                    &mut tsc,
                    &mut tb,
                    &mut got_w4[tile * ng4 * 256..][..ng4 * 256],
                    &mut got_sb4,
                );
                q8_pack::pack_tile_reg8_rows(
                    slice,
                    32,
                    n,
                    k,
                    tile,
                    &mut ts,
                    &mut tw8,
                    &mut tsc,
                    &mut tb,
                    &mut got_w8,
                    &mut got_sb8,
                )
                .unwrap();
                dr += 32;
            }
            r0 += rows;
        }
        assert_eq!(ref_w4, got_w4);
        assert_eq!(ref_sb4, got_sb4);
        assert_eq!(ref_w8, got_w8);
        assert_eq!(ref_sb8, got_sb8);
    }

    #[test]
    fn select_dflash2_bits_defaults_nvfp4_drafters_to_4_bit_and_honors_explicit_q4_q8_bf16_overrides()
     {
        // Upstream nvfp4_dense_test.zig:174
        assert_eq!(select_dflash2_bits(true, None, None), Some(4));
        assert_eq!(select_dflash2_bits(true, Some(1), None), Some(4));
        assert_eq!(select_dflash2_bits(true, Some(1), Some(1)), Some(4));
        assert_eq!(select_dflash2_bits(true, None, Some(1)), Some(8));
        assert_eq!(select_dflash2_bits(true, Some(0), Some(1)), Some(8));
        assert_eq!(select_dflash2_bits(true, Some(0), None), None);
        assert_eq!(select_dflash2_bits(true, Some(0), Some(0)), None);
        assert_eq!(select_dflash2_bits(false, None, None), None);
        assert_eq!(select_dflash2_bits(false, Some(0), Some(0)), None);
        assert_eq!(select_dflash2_bits(false, None, Some(1)), Some(8));
        assert_eq!(select_dflash2_bits(false, Some(1), None), Some(4));
        assert_eq!(select_dflash2_bits(false, Some(1), Some(1)), Some(4));
    }

    #[test]
    fn defer_dflash2_nvfp4_defers_only_nvfp4_quant_linear_weights_and_block_scales() {
        // Upstream nvfp4_dense_test.zig:189
        assert!(defer_dflash2_nvfp4("fc.weight", 2));
        assert!(defer_dflash2_nvfp4("fc.weight_scale", 2));
        assert!(!defer_dflash2_nvfp4("fc.weight_scale_2", 1));
        assert!(defer_dflash2_nvfp4("layers.0.self_attn.q_proj.weight", 2));
        assert!(defer_dflash2_nvfp4(
            "layers.0.self_attn.q_proj.weight_scale",
            2
        ));
        assert!(defer_dflash2_nvfp4(
            "candidate_selector.hidden_projection.weight_scale",
            2
        ));
        assert!(!defer_dflash2_nvfp4(
            "layers.0.attention_conv.kernel_projection.weight",
            2
        ));
        assert!(!defer_dflash2_nvfp4(
            "candidate_selector.predecessor_codebook",
            2
        ));
        assert!(!defer_dflash2_nvfp4("norm.weight", 1));
    }

    fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf_inkling2_{name}_{}_{n}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write temp fixture");
        path
    }

    fn safetensors_bytes(hdr: &str, payload_len: usize) -> Vec<u8> {
        let mut b = Vec::with_capacity(8 + hdr.len() + payload_len);
        b.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        b.extend_from_slice(hdr.as_bytes());
        b.resize(8 + hdr.len() + payload_len, 0);
        b
    }

    #[test]
    fn detect_dflash2_nvfp4_header_detects_valid_nvfp4_bf16_and_rejects_missing_scales() {
        // Upstream nvfp4_dense_test.zig:201
        let ok_hdr = concat!(
            "{\"fc.weight\":{\"dtype\":\"U8\",\"shape\":[2,16],\"data_offsets\":[0,32]},",
            "\"fc.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[32,36]},",
            "\"fc.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[36,40]},",
            "\"layers.0.attention_conv.kernel_projection.weight\":{\"dtype\":\"BF16\",\"shape\":[2,16],\"data_offsets\":[40,104]}}"
        );
        let ok_path = temp_file("nvfp4_ok", &safetensors_bytes(ok_hdr, 104));
        let info = detect_dflash2_nvfp4_header(&ok_path).expect("valid header");
        let _ = std::fs::remove_file(&ok_path);
        assert!(info.any_nvfp4 && info.all_quant_linears_nvfp4);
        assert_eq!(info.nvfp4_count, 1);
        assert_eq!(info.bf16_linear_count, 0);

        let bad_hdr = "{\"fc.weight\":{\"dtype\":\"U8\",\"shape\":[2,16],\"data_offsets\":[0,32]}}";
        let bad_path = temp_file("nvfp4_bad", &safetensors_bytes(bad_hdr, 32));
        let err = detect_dflash2_nvfp4_header(&bad_path).err();
        let _ = std::fs::remove_file(&bad_path);
        assert_eq!(err, Some(Error::UnexpectedDFlash2Tensor));
    }

    #[test]
    fn detect_dflash2_nvfp4_header_and_strip_decode_verify_real_baked_nvfp4_dflash2_artifact_when_present()
     {
        // Upstream nvfp4_dense_test.zig:236 (skipped when TF_TEST_NVFP4_MODEL is unset)
        let Ok(path) = std::env::var("TF_TEST_NVFP4_MODEL") else {
            return;
        };
        let path = std::path::PathBuf::from(path);
        let info = detect_dflash2_nvfp4_header(&path).expect("real artifact header");
        assert!(info.any_nvfp4 && info.all_quant_linears_nvfp4);
        assert_eq!(info.nvfp4_count, 37);
        assert_eq!(info.bf16_linear_count, 0);
        let bytes = std::fs::read(&path).expect("read artifact");
        let entries = parse_header_bytes(&bytes).expect("parse header");
        let hlen = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")) as usize;
        let data_start = 8 + hlen;
        let we = &entries["candidate_selector.hidden_projection.weight"];
        let se = &entries["candidate_selector.hidden_projection.weight_scale"];
        let ge = &entries["candidate_selector.hidden_projection.weight_scale_2"];
        let n = 256usize;
        let k = 2304usize;
        let codes = &bytes[data_start + we.begin as usize..data_start + we.end as usize];
        let scales = &bytes[data_start + se.begin as usize..data_start + se.end as usize];
        let g_raw = &bytes[data_start + ge.begin as usize..data_start + ge.end as usize];
        let global = validate_meta(
            we.dtype,
            &we.shape,
            codes.len(),
            se.dtype,
            &se.shape,
            scales.len(),
            ge.dtype,
            &ge.shape,
            g_raw,
            n,
            k,
        )
        .expect("valid metadata");
        let mut ref_bf16 = vec![0u16; n * k];
        let mut got_bf16 = vec![0u16; n * k];
        ref_nvfp4_bf16(codes, scales, global, n, k, &mut ref_bf16);
        let ng = k / GROUP;
        for r0 in [0usize, 128] {
            decode_strip_bf16(
                &codes[r0 * (k / 2)..][..128 * (k / 2)],
                &scales[r0 * ng..][..128 * ng],
                128,
                k,
                global,
                &mut got_bf16[r0 * k..][..128 * k],
            );
        }
        assert_eq!(ref_bf16, got_bf16);
    }

    #[test]
    fn detect_dflash2_nvfp4_header_auto_detects_nvfp4_conv_kernel_projection_weights() {
        // Upstream nvfp4_dense_test.zig:314
        let hdr = concat!(
            "{\"layers.0.attention_conv.kernel_projection.weight\":{\"dtype\":\"U8\",\"shape\":[2,16],\"data_offsets\":[0,32]},",
            "\"layers.0.attention_conv.kernel_projection.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[32,36]},",
            "\"layers.0.attention_conv.kernel_projection.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[36,40]},",
            "\"layers.0.mlp_conv.kernel_projection.weight\":{\"dtype\":\"U8\",\"shape\":[2,16],\"data_offsets\":[40,72]},",
            "\"layers.0.mlp_conv.kernel_projection.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,2],\"data_offsets\":[72,76]},",
            "\"layers.0.mlp_conv.kernel_projection.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[76,80]}}"
        );
        let mut bytes = safetensors_bytes(hdr, 80);
        let hlen = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")) as usize;
        let data = 8 + hlen;
        let g: f32 = 1.0;
        bytes[data + 36..data + 40].copy_from_slice(&g.to_le_bytes());
        bytes[data + 76..data + 80].copy_from_slice(&g.to_le_bytes());
        let path = temp_file("conv_nv4", &bytes);
        let info = detect_dflash2_nvfp4_header(&path).expect("valid header");
        let _ = std::fs::remove_file(&path);
        assert!(info.any_nvfp4);
        assert_eq!(info.nvfp4_count, 2);
    }

    // Local EXL3 reference unpack (for the decodeExl3EmbedRowF32 parity test).
    fn exl3_tile_states(halves: u16, tile: &[i16]) -> [u32; 256] {
        let mut ends = [0u32; 256];
        exl3_stream_ends(halves, &mut ends);
        let ring = (256 * u32::from(halves)) / 2;
        let mut states = [0u32; 256];
        for (p, state) in states.iter_mut().enumerate() {
            let start = (ends[p] + ring - 16) % ring;
            let mut s = 0u32;
            for b in 0..16u32 {
                let index = (start + b) % ring;
                let w32 = (index / 32) as usize;
                let within = 31 - (index % 32);
                let lo = tile[w32 * 2] as u16;
                let hi = tile[w32 * 2 + 1] as u16;
                let word = u32::from(lo) | (u32::from(hi) << 16);
                s = (s << 1) | ((word >> within) & 1);
            }
            *state = s;
        }
        states
    }

    fn exl3_unpack_ref(
        halves: u16,
        codebook: Exl3Codebook,
        trellis: &[i16],
        tiles_k: usize,
        tiles_n: usize,
        out: &mut [f32],
    ) {
        let n = tiles_n * 16;
        let words = halves as usize * 8;
        for p in 0..256usize {
            let lane = p / 8;
            let j = p % 8;
            let row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1);
            let col = lane / 4 + 8 * (j >> 2);
            for tk in 0..tiles_k {
                for tn in 0..tiles_n {
                    let tile = &trellis[(tk * tiles_n + tn) * words..][..words];
                    let states = exl3_tile_states(halves, tile);
                    out[(tk * 16 + row) * n + tn * 16 + col] =
                        exl3_codebook_value_f32(codebook, states[p] as u16);
                }
            }
        }
    }

    #[test]
    fn decode_exl3_embed_row_f32_matches_core_exl3_format_unpack_plus_128_point_fwht_for_mcg_k4_and_mul1_k3()
     {
        // Upstream nvfp4_dense_test.zig:340
        let vocab: usize = 32;
        let hidden: usize = 256;
        let svh: Vec<f32> = (0..hidden)
            .map(|i| if i % 2 == 0 { 0.75 } else { -1.25 })
            .collect();
        let suh: Vec<f32> = (0..vocab).map(|i| 0.5 + 0.03 * i as f32).collect();
        for (halves, cb) in [(8u16, Exl3Codebook::Mcg), (6, Exl3Codebook::Mul1)] {
            let words = halves as usize * 8;
            let mut trellis = vec![0i16; (vocab / 16) * (hidden / 16) * words];
            for (i, t) in trellis.iter_mut().enumerate() {
                let u: u16 = (((i as u64).wrapping_mul(2_654_435_761)) ^ ((i >> 3) as u64)) as u16;
                *t = u as i16;
            }
            let meta = validate_exl3_embed_meta(
                DType::I16,
                &[vocab / 16, hidden / 16, words],
                trellis.len() * 2,
                DType::F16,
                &[hidden],
                svh.len() * 2,
                DType::F16,
                &[vocab],
                suh.len() * 2,
                vocab,
                hidden,
                cb,
            )
            .unwrap();
            assert_eq!(meta.halves, u32::from(halves));
            let mut full = vec![0f32; vocab * hidden];
            exl3_unpack_ref(halves, cb, &trellis, vocab / 16, hidden / 16, &mut full);
            for tok in [0usize, 7, 15, 16, 23, 31] {
                let mut got = vec![0f32; hidden];
                decode_exl3_embed_row_f32(
                    halves, cb, &trellis, hidden, &svh, suh[tok], tok, &mut got,
                );
                let mut want = full[tok * hidden..][..hidden].to_vec();
                let mut b = 0usize;
                while b < hidden {
                    let mut step = 1usize;
                    while step < 128 {
                        let mut i = 0usize;
                        while i < 128 {
                            for j in 0..step {
                                let u = want[b + i + j];
                                let v = want[b + i + j + step];
                                want[b + i + j] = u + v;
                                want[b + i + j + step] = u - v;
                            }
                            i += step * 2;
                        }
                        step <<= 1;
                    }
                    for j in 0..128 {
                        want[b + j] = ((want[b + j] * 0.088_388_346) * svh[b + j]) * suh[tok];
                    }
                    b += 128;
                }
                for (&g, &e) in got.iter().zip(want.iter()) {
                    assert!((e - g).abs() <= 1e-6, "want {e}, got {g}");
                }
            }
        }
    }

    #[test]
    fn decode_nvfp4_row_f32_matches_decode_strip_bf16_round_trip_across_codebook_and_embed_row_shapes()
     {
        // Upstream nvfp4_dense_test.zig:395
        let k: usize = 256;
        let mut codes = [0u8; 128];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = ((i as u8).wrapping_mul(37)) ^ 0x5A;
        }
        let mut scales = [0u8; 16];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = if i % 2 == 0 { 0x38 } else { 0x40 };
        }
        let global: f32 = 0.125;
        let mut row_f32 = [0f32; 256];
        let mut row_bf16 = [0u16; 256];
        decode_nvfp4_row_f32(&codes, &scales, global, k, &mut row_f32);
        decode_strip_bf16(&codes, &scales, 1, k, global, &mut row_bf16);
        for (&v, &b) in row_f32.iter().zip(row_bf16.iter()) {
            assert_eq!(b, bf16_round::bits(v));
        }
    }
}
