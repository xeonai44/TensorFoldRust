//! Block-FP8 e4m3 (128x128 or 1x128 weight_scale_inv) detection and strip dequantization for Inkling 2 Mini.
//!
//! Port of `zig/src/families/inkling2/fp8_dense.zig` (237 lines). The family
//! crate keeps local dtype/header shapes (as `nvfp4_dense.rs` does); file
//! detection reads safetensors headers with `std::fs`.

use std::collections::BTreeMap;
use std::path::Path;

use crate::bf16_round;
use crate::nvfp4_dense::{DType, HeaderEntry};

/// The public unembedding tensor name (fp8_dense.zig:9 unembed_name).
pub const UNEMBED_NAME: &str = "model.llm.unembed.weight";
/// The dense attention matrices (fp8_dense.zig:10 attn_names).
pub const ATTN_NAMES: [&str; 6] = [
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wr_du",
    "gate_attn",
    "wo_ud",
];
/// Rows and columns one Block-FP8 scale covers (core/quant/fp8.block).
pub const BLOCK: usize = 128;

/// The module's refusals (fp8_dense.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnexpectedInkling2Tensor,
    BadSafetensors,
    OpenFailed,
    ShortRead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnexpectedInkling2Tensor => "UnexpectedInkling2Tensor",
            Error::BadSafetensors => "BadSafetensors",
            Error::OpenFailed => "OpenFailed",
            Error::ShortRead => "ShortRead",
        })
    }
}

impl std::error::Error for Error {}

/// Whether `name` is a dense attention projection (fp8_dense.zig:12 isAttnDenseName).
pub fn is_attn_dense_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("model.llm.layers.") else {
        return false;
    };
    let _ = rest;
    ATTN_NAMES
        .iter()
        .any(|m| name.ends_with(&format!(".attn.{m}.weight")))
}

/// f16 bit pattern to f32, matching the upstream f16 bitcast widen.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f64 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f64;
    let v = if exp == 0 {
        man / 1024.0 * 2f64.powi(-14)
    } else if exp == 0x1f {
        if man == 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        (1.0 + man / 1024.0) * 2f64.powi(exp - 15)
    };
    (sign * v) as f32
}

const fn two_pow(k: i32) -> f32 {
    let mut v = 1.0f32;
    let mut i = 0;
    while i < k {
        v *= 2.0;
        i += 1;
    }
    let mut j = 0;
    while j < -k {
        v /= 2.0;
        j += 1;
    }
    v
}

/// One e4m3 code's f32 value, matching `core/quant/fp8.e4m3` (0x7f/0xff NaN).
pub const fn e4m3_value(b: u8) -> f32 {
    if b & 0x7f == 0x7f {
        return f32::NAN;
    }
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as i32;
    let mag = if e == 0 {
        m as f32 * two_pow(-9)
    } else {
        (8 + m) as f32 * two_pow(e - 10)
    };
    if b & 0x80 != 0 { -mag } else { mag }
}

/// The LUT as a const table (built from [`e4m3_value`]).
pub static E4M3_F32: [f32; 256] = {
    let mut out = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = e4m3_value(i as u8);
        i += 1;
    }
    out
};

/// Upstream: `fp8_dense.zig:35  pub const ScaleShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleShape {
    pub nb: usize,
    pub kb: usize,
    pub row_block: usize,
}

/// Metal kernel scale dtype selector: 0 = f32, 1 = bf16, 2 = f16.
///
/// Upstream: `fp8_dense.zig:38  pub fn scaleDtypeId`.
pub fn scale_dtype_id(dtype: DType) -> Result<u32, Error> {
    match dtype {
        DType::F32 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(Error::UnexpectedTensor),
    }
}

fn blocks(n: usize) -> usize {
    n.div_ceil(BLOCK)
}

fn dtype_size(dtype: DType) -> Option<usize> {
    match dtype {
        DType::F32 | DType::I32 => Some(4),
        DType::BF16 | DType::F16 | DType::I16 => Some(2),
        DType::F8E4M3 | DType::U8 => Some(1),
    }
}

/// Validates a Block-FP8 (128x128 or 1x128) weight_scale_inv tensor metadata against an [n, k] weight matrix.
///
/// Upstream: `fp8_dense.zig:45  pub fn validateScaleMeta`.
pub fn validate_scale_meta(
    dtype: DType,
    shape: &[usize],
    bytes: usize,
    n: usize,
    k: usize,
) -> Result<ScaleShape, Error> {
    if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
        return Err(Error::UnexpectedTensor);
    }
    let dims: [usize; 2] = if shape.len() == 2 {
        [shape[0], shape[1]]
    } else if shape.len() == 4 && shape[1] == 1 && shape[3] == 1 {
        [shape[0], shape[2]]
    } else {
        return Err(Error::UnexpectedTensor);
    };
    let kb = blocks(k);
    if dims[1] != kb {
        return Err(Error::UnexpectedTensor);
    }
    let row_block: usize = if dims[0] == blocks(n) {
        BLOCK
    } else if dims[0] == n {
        1
    } else {
        return Err(Error::UnexpectedTensor);
    };
    let nb = dims[0];
    if bytes != nb * kb * dtype_size(dtype).ok_or(Error::UnexpectedTensor)? {
        return Err(Error::UnexpectedTensor);
    }
    Ok(ScaleShape {
        nb,
        kb,
        row_block,
    })
}

fn load_scale(dtype: DType, bytes: &[u8], i: usize) -> f32 {
    match dtype {
        DType::F32 => f32::from_le_bytes(bytes[4 * i..][..4].try_into().expect("4 bytes")),
        DType::BF16 => {
            f32::from_bits(u32::from(u16::from_le_bytes(bytes[2 * i..][..2].try_into().expect("2 bytes"))) << 16)
        }
        DType::F16 => f16_bits_to_f32(u16::from_le_bytes(
            bytes[2 * i..][..2].try_into().expect("2 bytes"),
        )),
        _ => unreachable!("validate_scale_meta admitted a float dtype"),
    }
}

/// Decodes `row_count` contiguous FP8 rows starting at `row_start` into BF16 using 128x128 or 1x128 scales.
///
/// Upstream: `fp8_dense.zig:57  pub fn decodeStripBf16`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn decode_strip_bf16(
    src_fp8: &[u8],
    row_start: usize,
    row_count: usize,
    k: usize,
    scale_dtype: DType,
    scale_bytes: &[u8],
    scale: ScaleShape,
    dst_bf16: &mut [u16],
) {
    assert_eq!(src_fp8.len(), row_count * k);
    assert_eq!(dst_bf16.len(), row_count * k);
    assert_eq!(scale.kb, blocks(k));
    assert!(scale.row_block == 1 || scale.row_block == BLOCK);
    assert_eq!(
        scale_bytes.len(),
        scale.nb * scale.kb * dtype_size(scale_dtype).expect("admitted scale dtype")
    );
    for dr in 0..row_count {
        let rb = (row_start + dr) / scale.row_block;
        assert!(rb < scale.nb);
        let srow = rb * scale.kb;
        let src_row = &src_fp8[dr * k..dr * k + k];
        let dst_row = &mut dst_bf16[dr * k..dr * k + k];
        for cb in 0..scale.kb {
            let s = load_scale(scale_dtype, scale_bytes, srow + cb);
            let c0 = cb * BLOCK;
            let c1 = k.min(c0 + BLOCK);
            for (code, out) in src_row[c0..c1].iter().zip(&mut dst_row[c0..c1]) {
                *out = bf16_round::bits(E4M3_F32[*code as usize] * s);
            }
        }
    }
}

/// Decodes sorted sparse `row_ids` inside `[row_base, ...)` from an FP8 strip buffer into BF16.
///
/// Upstream: `fp8_dense.zig:84  pub fn decodeRowsBf16`.
#[allow(clippy::too_many_arguments)] // upstream's shape
pub fn decode_rows_bf16(
    src_fp8: &[u8],
    row_ids: &[u32],
    row_base: usize,
    k: usize,
    scale_dtype: DType,
    scale_bytes: &[u8],
    scale: ScaleShape,
    dst_bf16: &mut [u16],
) {
    assert_eq!(dst_bf16.len(), row_ids.len() * k);
    for (i, id) in row_ids.iter().enumerate() {
        let local = *id as usize - row_base;
        decode_strip_bf16(
            &src_fp8[local * k..local * k + k],
            *id as usize,
            1,
            k,
            scale_dtype,
            scale_bytes,
            scale,
            &mut dst_bf16[i * k..i * k + k],
        );
    }
}

/// Upstream: `fp8_dense.zig:102  pub const EmbedFormat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbedFormat {
    #[default]
    Bf16,
    Fp8,
    Nvfp4,
    Exl3,
}

/// Upstream: `fp8_dense.zig:104  pub const TargetFormat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TargetFormat {
    pub fp8_attn: bool,
    pub fp8_unembed: bool,
    pub fp8_embed: bool,
    pub embed_format: EmbedFormat,
}

fn parse_header_bytes(bytes: &[u8], prefix: Option<&str>) -> Result<BTreeMap<String, HeaderEntry>, Error> {
    if bytes.len() < 8 {
        return Err(Error::ShortRead);
    }
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")) as usize;
    if bytes.len() < 8 + hlen {
        return Err(Error::ShortRead);
    }
    let json = &bytes[8..8 + hlen];
    let doc: serde_json::Value = serde_json::from_slice(json).map_err(|_| Error::BadSafetensors)?;
    let mut out = BTreeMap::new();
    for (key, v) in doc.as_object().ok_or(Error::BadSafetensors)? {
        if key == "__metadata__" {
            continue;
        }
        if let Some(p) = prefix {
            if !key.starts_with(p) {
                continue;
            }
        }
        let key = key.clone();
        let dtype = v
            .get("dtype")
            .and_then(|d| d.as_str())
            .and_then(DType::parse)
            .ok_or(Error::UnexpectedTensor)?;
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or(Error::UnexpectedTensor)?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize).ok_or(Error::UnexpectedTensor))
            .collect::<Result<_, _>>()?;
        let offs = v
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .ok_or(Error::UnexpectedTensor)?;
        if offs.len() != 2 {
            return Err(Error::UnexpectedTensor);
        }
        let begin = offs[0].as_u64().ok_or(Error::UnexpectedTensor)?;
        let end = offs[1].as_u64().ok_or(Error::UnexpectedTensor)?;
        out.insert(
            key,
            HeaderEntry {
                dtype,
                rank: shape.len(),
                shape,
                begin,
                end,
            },
        );
    }
    Ok(out)
}

/// Inspects a safetensors header file under `prefix` (fp8_dense.zig:119 parseHeaderFd).
pub fn parse_header_fd(
    path: &Path,
    prefix: Option<&str>,
) -> Result<BTreeMap<String, HeaderEntry>, Error> {
    let bytes = std::fs::read(path).map_err(|_| Error::OpenFailed)?;
    parse_header_bytes(&bytes, prefix)
}

/// Inspects shard headers under `model.llm.` to auto-detect Block-FP8 dense weights without loading shards.
///
/// Upstream: `fp8_dense.zig:135  pub fn detectTargetFormat`.
pub fn detect_target_format(files: &[&Path]) -> Result<TargetFormat, Error> {
    let mut embed_dtype: Option<DType> = None;
    let mut embed_exl3 = false;
    let mut unembed_dtype: Option<DType> = None;
    let mut attn_fp8 = 0usize;
    let mut attn_bf16 = 0usize;
    for path in files {
        let entries = parse_header_fd(path, Some("model.llm."))?;
        for (key, entry) in &entries {
            let dtype = entry.dtype;
            if key == "model.llm.embed.weight" {
                embed_dtype = Some(dtype);
            } else if key == "model.llm.embed.trellis" {
                embed_exl3 = true;
            } else if key == UNEMBED_NAME {
                unembed_dtype = Some(dtype);
            } else if is_attn_dense_name(key) {
                if dtype == DType::F8E4M3 {
                    attn_fp8 += 1;
                } else if dtype == DType::BF16 {
                    attn_bf16 += 1;
                } else {
                    return Err(Error::UnexpectedInkling2Tensor);
                }
            }
        }
    }
    if attn_fp8 > 0 && attn_bf16 > 0 {
        return Err(Error::UnexpectedInkling2Tensor);
    }
    let embed_format = if embed_exl3 {
        EmbedFormat::Exl3
    } else if embed_dtype == Some(DType::U8) {
        EmbedFormat::Nvfp4
    } else if embed_dtype == Some(DType::F8E4M3) {
        EmbedFormat::Fp8
    } else {
        EmbedFormat::Bf16
    };
    Ok(TargetFormat {
        fp8_attn: attn_fp8 > 0,
        fp8_unembed: unembed_dtype == Some(DType::F8E4M3),
        fp8_embed: embed_format == EmbedFormat::Fp8,
        embed_format,
    })
}

/// Upstream: `fp8_dense.zig:169  pub const DFlash2HeaderInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DFlash2HeaderInfo {
    pub all_linear_fp8: bool,
    pub any_fp8: bool,
}

/// Whether `name` is a DFlash2 linear projection weight (all non-norm/conv/codebook weights).
///
/// Upstream: `fp8_dense.zig:175  pub fn isDFlash2LinearName`.
pub fn is_dflash2_linear_name(name: &str) -> bool {
    if name == "fc.weight" || name == "candidate_selector.hidden_projection.weight" {
        return true;
    }
    if !name.starts_with("layers.") {
        return false;
    }
    [
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
        ".attention_conv.kernel_projection.weight",
        ".mlp_conv.kernel_projection.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix))
}

/// Checkpoint.addFileSplit predicate deferring all DFlash2 linear weights when all are Block-FP8.
///
/// Upstream: `fp8_dense.zig:195  pub fn deferDFlash2Linear`.
pub fn defer_dflash2_linear(name: &str, rank: usize) -> bool {
    rank == 2 && is_dflash2_linear_name(name)
}

/// Inspects a DFlash2 safetensors header to detect Block-FP8 linear projections.
///
/// Upstream: `fp8_dense.zig:199  pub fn detectDFlash2Header`.
pub fn detect_dflash2_header(path: &Path) -> Result<DFlash2HeaderInfo, Error> {
    let entries = parse_header_fd(path, None)?;
    let mut linear_count = 0usize;
    let mut fp8_count = 0usize;
    for (key, entry) in &entries {
        if !is_dflash2_linear_name(key) {
            continue;
        }
        linear_count += 1;
        if entry.dtype == DType::F8E4M3 {
            fp8_count += 1;
        }
    }
    Ok(DFlash2HeaderInfo {
        all_linear_fp8: linear_count > 0 && fp8_count == linear_count,
        any_fp8: fp8_count > 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_decode(
        codes: &[u8],
        n: usize,
        k: usize,
        scale_dtype: DType,
        scale_bytes: &[u8],
        row_block: usize,
        out: &mut [u16],
    ) {
        let kb = blocks(k);
        for r in 0..n {
            let rb = r / row_block;
            for cb in 0..kb {
                let s = load_scale(scale_dtype, scale_bytes, rb * kb + cb);
                let c0 = cb * BLOCK;
                let c1 = k.min(c0 + BLOCK);
                for c in c0..c1 {
                    out[r * k + c] = bf16_round::bits(E4M3_F32[codes[r * k + c] as usize] * s);
                }
            }
        }
    }

    #[test]
    fn e4m3_f32_lut_matches_known_values_and_nans_across_all_256_codes() {
        // upstream fp8_dense_test.zig:18
        assert_eq!(0.0, E4M3_F32[0]);
        assert_eq!(1.0, E4M3_F32[0x38]);
        assert_eq!(-448.0, E4M3_F32[0xfe]);
        assert!(E4M3_F32[0x7f].is_nan());
        assert!(E4M3_F32[0xff].is_nan());
        for i in 0..256u32 {
            let b = i as u8;
            let ref_v = if b & 0x7f == 0x7f {
                f64::NAN
            } else {
                let sign = if b & 0x80 != 0 { -1.0f64 } else { 1.0 };
                let e = ((b >> 3) & 0xf) as i32;
                let m = (b & 7) as f64;
                sign * if e == 0 {
                    m / 8.0 * 2f64.powi(-6)
                } else {
                    (1.0 + m / 8.0) * 2f64.powi(e - 7)
                }
            };
            let got = E4M3_F32[b as usize];
            if ref_v.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(ref_v as f32, got, "code {b:#x}");
            }
        }
    }

    #[test]
    fn decode_strip_bf16_matches_reference_across_f32_bf16_and_f16_scales() {
        // upstream fp8_dense_test.zig:28
        let n = 195usize;
        let k = 160usize;
        let nb = blocks(n);
        let kb = blocks(k);
        let codes: Vec<u8> = (0..n * k)
            .map(|i| {
                let raw = (i.wrapping_mul(53).wrapping_add(17) & 0xff) as u8;
                if raw & 0x7f == 0x7f { 0x7e } else { raw }
            })
            .collect();
        let f32_scales = [0.25f32, 1.5, 0.125, 2.0];
        let f32_bytes: Vec<u8> = f32_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bf16_scales: Vec<u16> = f32_scales
            .iter()
            .map(|&x| bf16_round::bits(x))
            .collect();
        let bf16_bytes: Vec<u8> = bf16_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let f16_scales: [u16; 4] = [0x3400, 0x3e00, 0x3000, 0x4000];
        let f16_bytes: Vec<u8> = f16_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        for (dtype, bytes) in [
            (DType::F32, f32_bytes),
            (DType::BF16, bf16_bytes),
            (DType::F16, f16_bytes),
        ] {
            let meta = validate_scale_meta(dtype, &[nb, 1, kb, 1], bytes.len(), n, k).unwrap();
            assert_eq!(nb, meta.nb);
            assert_eq!(kb, meta.kb);
            assert_eq!(BLOCK, meta.row_block);
            let mut reference = vec![0u16; n * k];
            ref_decode(&codes, n, k, dtype, &bytes, BLOCK, &mut reference);
            let mut got = vec![0u16; n * k];
            let mut r0 = 0usize;
            while r0 < n {
                let rows = 64.min(n - r0);
                decode_strip_bf16(
                    &codes[r0 * k..(r0 + rows) * k],
                    r0,
                    rows,
                    k,
                    dtype,
                    &bytes,
                    meta,
                    &mut got[r0 * k..(r0 + rows) * k],
                );
                r0 += rows;
            }
            assert_eq!(reference, got);
        }
    }

    #[test]
    fn shortlist_row_decode_reproduces_unembed_rows_across_scale_block_boundaries() {
        // upstream fp8_dense_test.zig:75
        let total = 260usize;
        let k = 160usize;
        let nb = blocks(total);
        let kb = blocks(k);
        let codes: Vec<u8> = (0..total * k)
            .map(|i| {
                let raw = (i.wrapping_mul(31).wrapping_add(5) & 0xff) as u8;
                if raw & 0x7f == 0x7f { 0x40 } else { raw }
            })
            .collect();
        let scales = [0.5f32, 2.0, 0.25, 4.0, 1.5, 0.75];
        let bytes: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut all = vec![0u16; total * k];
        ref_decode(&codes, total, k, DType::F32, &bytes, BLOCK, &mut all);
        let ids = [0u32, 127, 128, 255, 259];
        let mut got = vec![0u16; ids.len() * k];
        let meta = validate_scale_meta(DType::F32, &[nb, kb], bytes.len(), total, k).unwrap();
        decode_rows_bf16(&codes, &ids, 0, k, DType::F32, &bytes, meta, &mut got);
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(&all[*id as usize * k..][..k], &got[i * k..][..k]);
        }
    }

    #[test]
    fn detect_target_format_and_dflash2_header_identify_block_fp8_and_bf16_and_refuse_mixed() {
        // upstream fp8_dense_test.zig:100
        let root = std::env::temp_dir().join(format!("tf-inkling2-fp8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let write = |name: &str, hdr: &str| -> std::path::PathBuf {
            let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
            raw.extend_from_slice(hdr.as_bytes());
            raw.extend_from_slice(&[0u8; 64]);
            let p = root.join(name);
            std::fs::write(&p, raw).unwrap();
            p
        };
        let p1 = write(
            "fp8.safetensors",
            r#"{"model.llm.embed.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},"model.llm.unembed.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[16,32]},"model.llm.layers.0.attn.wq_du.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[32,48]}}"#,
        );
        let fmt = detect_target_format(&[&p1]).unwrap();
        assert!(fmt.fp8_attn && fmt.fp8_unembed && fmt.fp8_embed);
        let p2 = write(
            "df.safetensors",
            r#"{"fc.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},"layers.0.self_attn.q_proj.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[16,32]},"layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[32,40]}}"#,
        );
        let df = detect_dflash2_header(&p2).unwrap();
        assert!(df.all_linear_fp8 && df.any_fp8);
        assert!(defer_dflash2_linear("layers.0.mlp.down_proj.weight", 2));
        assert!(!defer_dflash2_linear("layers.0.input_layernorm.weight", 1));
        let p3 = write(
            "mixed.safetensors",
            r#"{"model.llm.layers.0.attn.wq_du.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},"model.llm.layers.0.attn.wk_dv.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[16,48]}}"#,
        );
        assert_eq!(
            Err(Error::UnexpectedInkling2Tensor),
            detect_target_format(&[&p3])
        );
        let p4 = write(
            "df_mixed.safetensors",
            r#"{"fc.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[0,16]},"layers.0.self_attn.q_proj.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[16,32]},"layers.0.attention_conv.kernel_projection.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[32,64]}}"#,
        );
        let dfm = detect_dflash2_header(&p4).unwrap();
        assert!(dfm.any_fp8 && !dfm.all_linear_fp8);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validate_scale_meta_and_decode_support_row_wise_scales() {
        // upstream fp8_dense_test.zig:181
        let n = 195usize;
        let k = 160usize;
        let kb = blocks(k);
        let codes: Vec<u8> = (0..n * k)
            .map(|i| {
                let raw = (i.wrapping_mul(41).wrapping_add(11) & 0xff) as u8;
                if raw & 0x7f == 0x7f { 0x7e } else { raw }
            })
            .collect();
        let mut f32_scales = vec![0f32; n * kb];
        let mut bf16_scales = vec![0u16; n * kb];
        let mut f16_scales = vec![0u16; n * kb];
        for r in 0..n {
            for cb in 0..kb {
                let idx = r * kb + cb;
                let val: f32 = if r == 1 || r == 128 {
                    16.0
                } else if r == 127 {
                    0.0625
                } else {
                    0.25 * ((idx % 7) + 1) as f32
                };
                f32_scales[idx] = val;
                bf16_scales[idx] = bf16_round::bits(val);
                f16_scales[idx] = f32_to_f16_bits(val);
            }
        }
        let f32_bytes: Vec<u8> = f32_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let bf16_bytes: Vec<u8> = bf16_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let f16_bytes: Vec<u8> = f16_scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        for (dtype, bytes) in [
            (DType::F32, f32_bytes),
            (DType::BF16, bf16_bytes),
            (DType::F16, f16_bytes),
        ] {
            let meta2 = validate_scale_meta(dtype, &[n, kb], bytes.len(), n, k).unwrap();
            assert_eq!((n, kb, 1), (meta2.nb, meta2.kb, meta2.row_block));
            let meta4 = validate_scale_meta(dtype, &[n, 1, kb, 1], bytes.len(), n, k).unwrap();
            assert_eq!(meta2, meta4);
            let mut reference = vec![0u16; n * k];
            ref_decode(&codes, n, k, dtype, &bytes, 1, &mut reference);
            let mut got = vec![0u16; n * k];
            let mut r0 = 0usize;
            while r0 < n {
                let rows = 64.min(n - r0);
                decode_strip_bf16(
                    &codes[r0 * k..(r0 + rows) * k],
                    r0,
                    rows,
                    k,
                    dtype,
                    &bytes,
                    meta2,
                    &mut got[r0 * k..(r0 + rows) * k],
                );
                r0 += rows;
            }
            assert_eq!(reference, got);
        }
        assert_eq!(
            Err(Error::UnexpectedTensor),
            validate_scale_meta(DType::F32, &[n - 1, kb], (n - 1) * kb * 4, n, k)
        );
        assert_eq!(
            Err(Error::UnexpectedTensor),
            validate_scale_meta(DType::F32, &[n, kb + 1], n * (kb + 1) * 4, n, k)
        );
        assert_eq!(
            Err(Error::UnexpectedTensor),
            validate_scale_meta(DType::F32, &[n, kb], n * kb * 4 - 4, n, k)
        );
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let man = bits & 0x7fffff;
        if exp < -14 {
            return sign;
        }
        let e16 = (exp + 15) as u16;
        let m16 = (man >> 13) as u16;
        sign | (e16 << 10) | m16
    }

    #[test]
    fn decode_rows_bf16_supports_row_wise_scales() {
        // upstream fp8_dense_test.zig:246
        let vocab = 150usize;
        let k = 192usize;
        let kb = blocks(k);
        let codes: Vec<u8> = (0..vocab * k)
            .map(|i| {
                let raw = (i.wrapping_mul(59).wrapping_add(3) & 0xff) as u8;
                if raw & 0x7f == 0x7f { 0x38 } else { raw }
            })
            .collect();
        let mut scales = vec![0f32; vocab * kb];
        for r in 0..vocab {
            for cb in 0..kb {
                scales[r * kb + cb] = if r == 127 {
                    8.0
                } else if r == 128 {
                    0.125
                } else {
                    0.5 * (((r + cb) % 5) + 1) as f32
                };
            }
        }
        let bytes: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
        let meta = validate_scale_meta(DType::F32, &[vocab, kb], bytes.len(), vocab, k).unwrap();
        assert_eq!(1, meta.row_block);
        let mut all = vec![0u16; vocab * k];
        ref_decode(&codes, vocab, k, DType::F32, &bytes, 1, &mut all);
        let ids = [0u32, 63, 127, 128, 149];
        let mut got = vec![0u16; ids.len() * k];
        decode_rows_bf16(&codes, &ids, 0, k, DType::F32, &bytes, meta, &mut got);
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(&all[*id as usize * k..][..k], &got[i * k..][..k]);
        }
    }
}
