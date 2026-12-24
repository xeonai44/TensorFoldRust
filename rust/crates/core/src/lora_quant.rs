//! Adapter factor dtypes converted to f32.
//!
//! Minimal port of `zig/src/core/lora_quant.zig` (112 lines): only the
//! adapter-factor conversion the runtime overlay path needs (upstream
//! `toF32`, lora_quant.zig:86) is ported here. The MLX affine quantizer
//! and merge comparison helpers in upstream `lora_quant.zig` are not
//! required by `runtime_lora_overlay.zig` and remain unported.

use crate::affine4_host;
use crate::day0_loader;
use tensorfold_safetensors::DType;

/// Why a factor's bytes could not be converted
/// (upstream lora_quant.zig:86 error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedDType,
    BadLength,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedDType => "UnsupportedDType",
            Error::BadLength => "BadLength",
        })
    }
}

impl std::error::Error for Error {}

/// A tensor's values as f32: f32, bf16 and f16 are the dtypes checkpoints
/// and PEFT adapters save.
///
/// Upstream: `lora_quant.zig:86  pub fn toF32`. Upstream converts f16 with
/// Zig's `@floatCast`; the port uses core's exact binary16 decoder
/// (`day0_loader::f16_to_f32`) and bf16 widening (`affine4_host::f32_of`).
///
/// # Errors
/// [`Error::UnsupportedDType`] for another dtype, [`Error::BadLength`] when
/// `bytes` does not hold exactly one element per output value.
pub fn to_f32(dtype: DType, bytes: &[u8], out: &mut [f32]) -> Result<(), Error> {
    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => {}
        _ => return Err(Error::UnsupportedDType),
    }
    let expected = out
        .len()
        .checked_mul(dtype.size())
        .ok_or(Error::BadLength)?;
    if bytes.len() != expected {
        return Err(Error::BadLength);
    }
    match dtype {
        DType::F32 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        DType::BF16 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *o = affine4_host::f32_of(bits);
            }
        }
        DType::F16 => {
            for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *o = day0_loader::f16_to_f32(bits);
            }
        }
        // validate_factor has already refused every other dtype; the match
        // stays exhaustive without an unreachable branch.
        _ => return Err(Error::UnsupportedDType),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lora_quant_test.zig:89  test "adapter factors read as f32
    /// from f32, bf16 and f16 bytes"`.
    #[test]
    fn adapter_factors_read_as_f32_from_f32_bf16_and_f16_bytes() {
        let mut out = [0.0f32; 2];
        to_f32(DType::BF16, &[0x80, 0x3f, 0x00, 0xc0], &mut out).unwrap(); // 1.0, -2.0
        assert_eq!(out, [1.0, -2.0]);
        to_f32(DType::F16, &[0x00, 0x3c, 0x00, 0xc0], &mut out).unwrap();
        assert_eq!(out, [1.0, -2.0]);
        to_f32(DType::F32, &[0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0], &mut out).unwrap();
        assert_eq!(out, [1.0, -2.0]);
        assert_eq!(
            to_f32(DType::U8, &[0, 0], &mut out),
            Err(Error::UnsupportedDType)
        );
        assert_eq!(
            to_f32(DType::F32, &[0, 0, 0x80, 0x3f], &mut out),
            Err(Error::BadLength)
        );
    }
}
