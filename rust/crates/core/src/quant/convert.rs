//! Host-side element conversions the Python loader does with torch:
//! `.float()` and bf16 rounding.
//!
//! Port of `zig/src/core/quant/convert.zig` (90 lines).

use crate::bf16_round;
use tensorfold_safetensors::dtype::DType;
use tensorfold_safetensors::Tensor;

/// The conversion's refusals (upstream's `UnexpectedTensor` and the
/// allocator's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    UnexpectedTensor,
    UnsupportedQuantization,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for Error {}

/// The element count of a tensor's shape.
fn numel(src: &Tensor<'_>) -> usize {
    src.shape.iter().product()
}

/// One element as fp32 (bf16 and fp16 widen exactly) (upstream
/// convert.zig:13 load).
pub fn load(dtype: DType, bytes: &[u8], i: usize) -> f32 {
    match dtype {
        DType::F32 => f32::from_le_bytes(bytes[4 * i..][..4].try_into().expect("4 bytes")),
        DType::BF16 => f32::from_bits(
            (u16::from_le_bytes(bytes[2 * i..][..2].try_into().expect("2 bytes")) as u32) << 16,
        ),
        DType::F16 => crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
            bytes[2 * i..][..2].try_into().expect("2 bytes"),
        )) as f32,
        _ => unreachable!("the callers admitted a float dtype"),
    }
}

/// Whether the dtype is a float (upstream convert.zig:22 isFloat).
pub fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

/// The group-table dtypes the kernels read as stored (upstream
/// convert.zig:30 tableDtype).
pub fn table_dtype(dtype: DType) -> bool {
    dtype == DType::F32 || dtype == DType::BF16 || dtype == DType::F16
}

/// torch's fp32 -> bf16: round to nearest even, NaN stays a NaN (upstream
/// convert.zig:35 `bf16`).
pub use bf16_round::bits as bf16;

/// Writes `src` as little-endian fp32 into `dst` (4 bytes an element)
/// (upstream convert.zig:38 widenInto).
pub fn widen_into(dst: &mut [u8], src: &Tensor<'_>) -> Result<(), Error> {
    let n = numel(src);
    if dst.len() != n * 4 {
        return Err(Error::UnexpectedTensor);
    }
    match src.dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            for i in 0..n {
                dst[4 * i..][..4].copy_from_slice(&load(src.dtype, src.data, i).to_le_bytes());
            }
        }
        DType::F64 => {
            for i in 0..n {
                let v = f64::from_le_bytes(src.data[8 * i..][..8].try_into().expect("8 bytes"));
                dst[4 * i..][..4].copy_from_slice(&(v as f32).to_le_bytes());
            }
        }
        _ => return Err(Error::UnexpectedTensor),
    }
    Ok(())
}

/// `.float().contiguous()` of a floating tensor (an fp32 tensor is shared,
/// not copied) (upstream convert.zig:52 float32; the port's `Cow` carries
/// the shared-or-widened bytes).
pub fn float32<'a>(src: &'a Tensor<'_>) -> Result<std::borrow::Cow<'a, [u8]>, Error> {
    if src.dtype == DType::F32 {
        return Ok(std::borrow::Cow::Borrowed(src.data));
    }
    let mut out = vec![0u8; numel(src) * 4];
    widen_into(&mut out, src)?;
    Ok(std::borrow::Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        // upstream convert.zig:59's test
        assert_eq!(bf16(1.0), 0x3F80);
        assert_eq!(bf16(f32::from_bits(0x3F807FFF)), 0x3F80);
        assert_eq!(bf16(f32::from_bits(0x3F818000)), 0x3F82);
        assert_eq!(bf16(f32::from_bits(0x3F808000)), 0x3F80);
        assert!(f32::from_bits((bf16(f32::NAN) as u32) << 16).is_nan());
    }

    #[test]
    fn the_loader_bf16_equals_the_old_spellings_bits_on_zeros_subnormals_infinities_nans_and_ties() {
        // upstream convert.zig:67's test, the exhaustive sweeps scaled
        // (the full 2^25 + 2^22 run is upstream's; the property is local)
        fn spelled(x: f32) -> u16 {
            let bits = x.to_bits();
            if x.is_nan() {
                return ((bits >> 16) | 0x40) as u16;
            }
            ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16
        }
        let kept = |u: u32| {
            let v = f32::from_bits(u);
            let h = bf16(v);
            assert_eq!(spelled(v), h);
            if v.is_nan() {
                assert!(bf16_round::value(h).is_nan());
            }
        };
        for i in 0..(1u32 << 20) {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept((i >> 24) << 31 | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 12) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept(hi << 16 | lo);
            }
        }
        let mut state = 1863u64;
        for _ in 0..(1 << 16) {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            kept((z ^ (z >> 31)) as u32);
        }
    }

    #[test]
    fn the_widen_reads_every_element_and_refuses_a_wrong_size() {
        let bytes = [0x80u8, 0x3F, 0x00, 0x00, 0x00, 0x40]; // bf16 1.0, f32 2.0
        let t = Tensor {
            dtype: DType::BF16,
            shape: &[1],
            data: &bytes[0..2],
        };
        let mut out = [0u8; 4];
        widen_into(&mut out, &t).unwrap();
        assert_eq!(f32::from_le_bytes(out[..4].try_into().unwrap()), 1.0);
        let t2 = Tensor {
            dtype: DType::F32,
            shape: &[1],
            data: &bytes[2..],
        };
        widen_into(&mut out, &t2).unwrap();
        assert_eq!(f32::from_le_bytes(out[..4].try_into().unwrap()), 2.0);
        assert_eq!(widen_into(&mut out[..3], &t2), Err(Error::UnexpectedTensor));
        // an f32 tensor shares its bytes; a bf16 one widens into new
        let shared = float32(&t2).unwrap();
        assert!(matches!(shared, std::borrow::Cow::Borrowed(_)));
        let widened = float32(&t).unwrap();
        assert!(matches!(widened, std::borrow::Cow::Owned(_)));
        assert!(is_float(DType::BF16) && !is_float(DType::U8));
        assert!(table_dtype(DType::F16) && !table_dtype(DType::I32));
    }
}
