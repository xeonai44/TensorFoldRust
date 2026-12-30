//! Host dequantization helpers for GLM CUDA TFQ3: BF16, block-FP8 and MLX
//! Q4/Q8 affine tensors into contiguous BF16.
//!
//! Port of the host-visible half of `zig/src/families/glm/cuda_tfq3_dequant.zig`:
//! `bf16f` (:13), `e4m3ToF32` (:48), `e4m3_lut` (:61),
//! `readBlockFp8Scales` (:69), `dequantBlockFp8ToBf16` (:112) and
//! `dequantToBf16` (:125), plus the dequantization walk of
//! `cuda_tfq3_test.zig:113`. The device upload/stack helpers (`uploadBuf`,
//! `uploadF32Slice`, `uploadF32`, `uploadNorm`, `stackDequantPadded`,
//! `stackDequantSliced`, `stackDequant`, `tryLoadFp8gSlice`, `tryLoadFp8g`,
//! `loadMtpExperts`) need the CUDA driver/kernels and remain unported gaps.

use tensorfold_core::bf16_round;
use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::quant::convert;
use tensorfold_safetensors::{DType, Tensor};

/// Why a host dequant read refused.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Checkpoint(CheckpointError),
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Checkpoint(e) => e.fmt(f),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
        }
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        Error::Checkpoint(e)
    }
}

/// BF16 bits widened exactly to f32.
///
/// Upstream: `cuda_tfq3_dequant.zig:13  pub fn bf16f`.
#[must_use]
pub fn bf16f(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Exact IEEE FP8 E4M3FN -> f32 conversion (normal, subnormal, signed zero,
/// NaN; max finite 448.0).
///
/// Upstream: `cuda_tfq3_dequant.zig:48  pub fn e4m3ToF32`.
#[must_use]
pub const fn e4m3_to_f32(code: u8) -> f32 {
    let sign: u32 = ((code >> 7) as u32) << 31;
    let exp: u32 = ((code >> 3) & 0xf) as u32;
    let man: u32 = (code & 0x7) as u32;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let mag = (man as f32) * f32::from_bits(0x3b00_0000); // 2^-9
        return if sign != 0 { -mag } else { mag };
    }
    if exp == 15 && man == 7 {
        return f32::NAN;
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (man << 20))
}

const fn build_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = e4m3_to_f32(i as u8);
        i += 1;
    }
    lut
}

/// The 256-entry E4M3FN table (`cuda_tfq3_dequant.zig:61  e4m3_lut`).
pub const E4M3_LUT: [f32; 256] = build_e4m3_lut();

fn numel(t: &Tensor<'_>) -> usize {
    t.shape.iter().product()
}

/// Reads 128x128 block-FP8 scale_inv (`<mod>.weight_scale_inv` or
/// `<mod>.weight_scale`, F32/BF16/F16) as `Vec<f32>`.
///
/// Upstream: `cuda_tfq3_dequant.zig:69  pub fn readBlockFp8Scales`.
///
/// # Errors
/// The checkpoint lookup or an unexpected scale dtype/shape/byte length.
pub fn read_block_fp8_scales(
    ck: &Checkpoint,
    mod_path: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<Vec<f32>>, Error> {
    let inv_name = format!("{mod_path}.weight_scale_inv");
    let ts = if ck.has(&inv_name) {
        ck.get(&inv_name)?
    } else {
        let sc_name = format!("{mod_path}.weight_scale");
        if !ck.has(&sc_name) {
            return Ok(None);
        }
        ck.get(&sc_name)?
    };
    if ts.dtype != DType::F32 && ts.dtype != DType::BF16 && ts.dtype != DType::F16 {
        return Ok(None);
    }
    let rb = rows.div_ceil(128);
    let cb = cols.div_ceil(128);
    let shape_ok = match ts.shape.len() {
        2 => ts.shape[0] == rb && ts.shape[1] == cb,
        4 => ts.shape[0] == rb && ts.shape[1] == 1 && ts.shape[2] == cb && ts.shape[3] == 1,
        _ => false,
    };
    let n = rb.checked_mul(cb).ok_or(Error::UnexpectedTensor)?;
    if !shape_ok || numel(&ts) != n {
        return Err(Error::UnexpectedTensor);
    }
    let bytes = match ts.dtype {
        DType::F32 => n.checked_mul(4).ok_or(Error::UnexpectedTensor)?,
        DType::BF16 | DType::F16 => n.checked_mul(2).ok_or(Error::UnexpectedTensor)?,
        _ => return Err(Error::UnexpectedTensor),
    };
    if ts.data.len() != bytes {
        return Err(Error::UnexpectedTensor);
    }
    let mut scales = Vec::with_capacity(n);
    for idx in 0..n {
        scales.push(convert::load(ts.dtype, ts.data, idx));
    }
    Ok(Some(scales))
}

/// Dequantizes 128x128 block-FP8 (`codes [rows, cols]`, `scale_inv
/// [ceil(rows/128), ceil(cols/128)]`) to BF16.
///
/// Upstream: `cuda_tfq3_dequant.zig:112  pub fn dequantBlockFp8ToBf16`.
///
/// # Panics
/// When `codes`, `scale_inv` or `out` is shorter than the geometry reads;
/// upstream has the same unchecked slice preconditions.
pub fn dequant_block_fp8_to_bf16(
    codes: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [u16],
) {
    let cb = cols.div_ceil(128);
    for r in 0..rows {
        let srow = &scale_inv[(r / 128) * cb..][..cb];
        let wrow = &codes[r * cols..][..cols];
        let orow = &mut out[r * cols..][..cols];
        for c in 0..cols {
            orow[c] = bf16_round::bits(E4M3_LUT[wrow[c] as usize] * srow[c / 128]);
        }
    }
}

/// Dequantizes a BF16, Block-FP8, or MLX affine (4/8-bit, g32/g64) tensor
/// into contiguous BF16 `[rows, cols]`.
///
/// Upstream: `cuda_tfq3_dequant.zig:125  pub fn dequantToBf16`.
///
/// # Errors
/// The checkpoint lookup or an unexpected dtype/shape/scale refusal.
pub fn dequant_to_bf16(
    ck: &Checkpoint,
    mod_path: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, Error> {
    let tw = ck.get(&format!("{mod_path}.weight"))?;
    let out_len = rows.checked_mul(cols).ok_or(Error::UnexpectedTensor)?;
    if tw.dtype == DType::BF16 {
        if numel(&tw) != out_len || tw.data.len() != out_len * 2 {
            return Err(Error::UnexpectedTensor);
        }
        return Ok(tw
            .data
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect());
    }
    if tw.dtype == DType::F8E4M3 {
        if numel(&tw) != out_len || tw.data.len() != out_len {
            return Err(Error::UnexpectedTensor);
        }
        let scales =
            read_block_fp8_scales(ck, mod_path, rows, cols)?.ok_or(Error::UnexpectedTensor)?;
        let mut out = vec![0u16; out_len];
        dequant_block_fp8_to_bf16(tw.data, &scales, rows, cols, &mut out);
        return Ok(out);
    }
    if tw.dtype != DType::U32 {
        return Err(Error::UnexpectedTensor);
    }
    let ts = ck.get(&format!("{mod_path}.scales"))?;
    let tb = ck.get(&format!("{mod_path}.biases"))?;
    if ts.dtype != DType::BF16 || tb.dtype != DType::BF16 || numel(&ts) != numel(&tb) {
        return Err(Error::UnexpectedTensor);
    }
    if rows == 0 || cols == 0 {
        return Err(Error::UnexpectedTensor);
    }
    let tw_numel = numel(&tw);
    let ts_numel = numel(&ts);
    let w_cols = tw_numel / rows;
    let groups = ts_numel / rows;
    if w_cols.checked_mul(rows) != Some(tw_numel)
        || groups.checked_mul(rows) != Some(ts_numel)
        || groups == 0
        || cols % groups != 0
    {
        return Err(Error::UnexpectedTensor);
    }
    let group_size = cols / groups;
    let bits = w_cols.checked_mul(32).ok_or(Error::UnexpectedTensor)? / cols;
    if (bits != 4 && bits != 8) || w_cols.checked_mul(32) != cols.checked_mul(bits) {
        return Err(Error::UnexpectedTensor);
    }
    let per_word: usize = 32 / bits;
    let mask: u32 = if bits == 8 { 0xff } else { 0xf };
    let need_w = rows.checked_mul(w_cols).and_then(|n| n.checked_mul(4));
    let need_t = rows.checked_mul(groups).and_then(|n| n.checked_mul(2));
    if tw.data.len() != need_w.unwrap_or(usize::MAX)
        || ts.data.len() != need_t.unwrap_or(usize::MAX)
        || tb.data.len() != need_t.unwrap_or(usize::MAX)
    {
        return Err(Error::UnexpectedTensor);
    }
    let mut out = vec![0u16; out_len];
    for r in 0..rows {
        let wrow = &tw.data[r * w_cols * 4..][..w_cols * 4];
        let srow = &ts.data[r * groups * 2..][..groups * 2];
        let brow = &tb.data[r * groups * 2..][..groups * 2];
        for c in 0..cols {
            let word = u32::from_le_bytes(
                wrow[(c / per_word) * 4..][..4]
                    .try_into()
                    .expect("four bytes"),
            );
            let code = ((word >> (bits * (c % per_word))) & mask) as f32;
            let g = c / group_size;
            let sv = bf16f(u16::from_le_bytes(
                srow[2 * g..][..2].try_into().expect("two bytes"),
            ));
            let bv = bf16f(u16::from_le_bytes(
                brow[2 * g..][..2].try_into().expect("two bytes"),
            ));
            out[r * cols + c] = bf16_round::bits(code * sv + bv);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tensorfold_core::shard_edit;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> TempDir {
            let id = NEXT.fetch_add(1, Ordering::SeqCst);
            let dir = std::env::temp_dir().join(format!(
                "tensorfold-glm-tfq3-dequant-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("temp dir");
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Mirrors `cuda_tfq3_test.zig:113`: e4m3ToF32 and 128x128 block-FP8
    /// dequantization accuracy across F32/BF16/F16 scale_inv and a 4-dim
    /// `weight_scale`.
    #[test]
    fn cuda_tfq3_e4m3_to_f32_and_128x128_block_fp8_dequantization_accuracy() {
        assert_eq!(0x0000_0000, e4m3_to_f32(0x00).to_bits());
        assert_eq!(0x8000_0000, e4m3_to_f32(0x80).to_bits());
        assert_eq!(2f32.powi(-9), e4m3_to_f32(0x01));
        assert_eq!(7.0 * 2f32.powi(-9), e4m3_to_f32(0x07));
        assert_eq!(-(2f32.powi(-9)), e4m3_to_f32(0x81));
        assert_eq!(2f32.powi(-6), e4m3_to_f32(0x08));
        assert_eq!(1.0, e4m3_to_f32(0x38));
        assert_eq!(-2.0, e4m3_to_f32(0xc0));
        assert_eq!(448.0, e4m3_to_f32(0x7e));
        assert_eq!(-448.0, e4m3_to_f32(0xfe));
        assert!(e4m3_to_f32(0x7f).is_nan());
        assert!(e4m3_to_f32(0xff).is_nan());

        for (i, &lut_value) in E4M3_LUT.iter().enumerate() {
            let b = i as u8;
            let got = e4m3_to_f32(b);
            let reference = tensorfold_core::quant::fp8::e4m3(b) as f32;
            if b & 0x7f == 0x7f {
                assert!(got.is_nan());
            } else {
                assert_eq!(reference, got);
                assert_eq!(got, lut_value);
            }
        }

        let rows = 130usize;
        let cols = 258usize;
        let mut codes = vec![0x38u8; rows * cols];
        codes[127] = 0x3c;
        codes[128] = 0xc0;
        codes[256] = 0x01;
        codes[128 * cols] = 0x7e;
        codes[129 * cols + 257] = 0xbc;

        let scales_f32 = [0.5f32, 2.0, 4.0, 0.25, 1.5, 0.125];
        let mut out = vec![0u16; rows * cols];
        dequant_block_fp8_to_bf16(&codes, &scales_f32, rows, cols, &mut out);

        assert_eq!(bf16_round::bits(1.0 * 0.5), out[0]);
        assert_eq!(bf16_round::bits(1.5 * 0.5), out[127]);
        assert_eq!(bf16_round::bits(-2.0 * 2.0), out[128]);
        assert_eq!(bf16_round::bits(2f32.powi(-9) * 4.0), out[256]);
        assert_eq!(bf16_round::bits(448.0 * 0.25), out[128 * cols]);
        assert_eq!(bf16_round::bits(-1.5 * 0.125), out[129 * cols + 257]);

        let mut scales_bf16 = [0u16; 6];
        let mut scales_f16 = [0u16; 6];
        for (idx, &sv) in scales_f32.iter().enumerate() {
            scales_bf16[idx] = bf16_round::bits(sv);
            scales_f16[idx] = exl3_f16_bits(sv);
        }
        let scales_f32_bytes: Vec<u8> = scales_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scales_bf16_bytes: Vec<u8> = scales_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scales_f16_bytes: Vec<u8> = scales_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensors = [
            shard_edit::New {
                name: "m_f32.weight",
                dtype: DType::F8E4M3,
                shape: &[rows, cols],
                bytes: &codes,
            },
            shard_edit::New {
                name: "m_f32.weight_scale_inv",
                dtype: DType::F32,
                shape: &[2, 3],
                bytes: &scales_f32_bytes,
            },
            shard_edit::New {
                name: "m_bf16.weight",
                dtype: DType::F8E4M3,
                shape: &[rows, cols],
                bytes: &codes,
            },
            shard_edit::New {
                name: "m_bf16.weight_scale_inv",
                dtype: DType::BF16,
                shape: &[2, 3],
                bytes: &scales_bf16_bytes,
            },
            shard_edit::New {
                name: "m_f16.weight",
                dtype: DType::F8E4M3,
                shape: &[rows, cols],
                bytes: &codes,
            },
            shard_edit::New {
                name: "m_f16.weight_scale_inv",
                dtype: DType::F16,
                shape: &[2, 3],
                bytes: &scales_f16_bytes,
            },
            shard_edit::New {
                name: "m_4d.weight",
                dtype: DType::F8E4M3,
                shape: &[rows, cols],
                bytes: &codes,
            },
            shard_edit::New {
                name: "m_4d.weight_scale",
                dtype: DType::F32,
                shape: &[2, 1, 3, 1],
                bytes: &scales_f32_bytes,
            },
        ];
        let tmp = TempDir::new();
        shard_edit::create(&tmp.0.join("model.safetensors"), &[], &tensors).expect("shard");
        let ck = Checkpoint::open(&tmp.0).expect("checkpoint");
        for name in ["m_f32", "m_bf16", "m_f16", "m_4d"] {
            let got = dequant_to_bf16(&ck, name, rows, cols).unwrap();
            assert_eq!(out, got, "{name}");
        }
        ck.close();
    }

    /// Host f32 -> f16 bits for the test fixture's small exact scales (Apple's
    /// `std.math` has no f16 cast helper in core; values 0.125..4.0 are exact
    /// in fp16 and round-to-nearest-even via `tensorfold_core`'s helper).
    fn exl3_f16_bits(v: f32) -> u16 {
        // scales are exact binary fractions: search the fp16 encoding directly
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let man = bits & 0x7f_ffff;
        let e16 = exp - 127 + 15;
        assert!((1..=30).contains(&e16));
        assert_eq!(man & 0x1fff, 0, "fixture scale must be exact in fp16");
        sign | ((e16 as u16) << 10) | ((man >> 13) as u16)
    }
}
