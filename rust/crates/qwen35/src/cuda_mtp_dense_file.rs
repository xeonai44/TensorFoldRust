//! Discovery and host-side norm conversion for the Loop's dense MTP
//! checkpoint.
//!
//! Port of `zig/src/families/qwen3_5/cuda_mtp_dense_file.zig` (45 lines):
//! the root/child/direct shard discovery, the raw-BF16 norm rule, the
//! float32-to-BF16 shift and the projection shape check.

use std::path::Path;

use tensorfold_core::DType;

use crate::cuda_mtp_weights::MtpError;

/// Which file's tensors: root `mtp.safetensors`, the `mtp/` child or the
/// directory itself.
///
/// Upstream: `cuda_mtp_dense_file.zig:5  pub const Location`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    Root,
    Child,
    Direct,
}

fn has_shards(path: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|entry| {
        entry
            .file_name()
            .to_string_lossy()
            .ends_with(".safetensors")
            && entry.path().is_file()
    })
}

/// Root file wins; then the mtp child, or the mtp directory itself.
///
/// Upstream: `cuda_mtp_dense_file.zig:19  pub fn discover`.
///
/// # Errors
/// [`MtpError::NoLoopMtpFile`] when none of the three locations holds shards.
pub fn discover(dir: &Path) -> Result<Location, MtpError> {
    if dir.join("mtp.safetensors").is_file() {
        return Ok(Location::Root);
    }
    let child = dir.join("mtp");
    if has_shards(&child) {
        return Ok(Location::Child);
    }
    if dir.file_name().and_then(|n| n.to_str()) == Some("mtp") && has_shards(dir) {
        return Ok(Location::Direct);
    }
    Err(MtpError::NoLoopMtpFile)
}

/// Only the ordinary RMSNorm kernels can add one to a BF16 weight during
/// execution.
///
/// Upstream: `cuda_mtp_dense_file.zig:29  pub fn rawNorm`.
///
/// # Errors
/// [`MtpError::UnexpectedTensor`] for another dtype or shape.
pub fn raw_norm(dtype: DType, shape: &[usize], n: usize, supports_raw: bool) -> Result<bool, MtpError> {
    if dtype == DType::BF16 && shape == [n] {
        return Ok(supports_raw);
    }
    if dtype == DType::F32 && shape == [n] {
        return Ok(false);
    }
    Err(MtpError::UnexpectedTensor)
}

/// Pre-shift an HF norm in FP32, rounding once to BF16 for kernels that need
/// pre-shifted weights.
///
/// Upstream: `cuda_mtp_dense_file.zig:34  pub fn shift`.
///
/// # Errors
/// [`MtpError::UnexpectedTensor`] for another dtype or length.
pub fn shift(dtype: DType, bytes: &[u8], out: &mut [u16]) -> Result<(), MtpError> {
    let width = match dtype {
        DType::BF16 => 2,
        DType::F32 => 4,
        _ => return Err(MtpError::UnexpectedTensor),
    };
    if bytes.len() != out.len() * width {
        return Err(MtpError::UnexpectedTensor);
    }
    for (i, o) in out.iter_mut().enumerate() {
        let x: f32 = if dtype == DType::BF16 {
            let bits = u16::from_le_bytes(bytes[2 * i..][..2].try_into().expect("2 bytes"));
            f32::from_bits(u32::from(bits) << 16)
        } else {
            f32::from_le_bytes(bytes[4 * i..][..4].try_into().expect("4 bytes"))
        };
        *o = tensorfold_core::bf16_round::bits(1.0 + x);
    }
    Ok(())
}

/// Upstream: `cuda_mtp_dense_file.zig:42  pub fn projection`.
///
/// # Errors
/// [`MtpError::UnexpectedTensor`] unless BF16 `[n, k]`.
pub fn projection(dtype: DType, shape: &[usize], n: usize, k: usize) -> Result<(), MtpError> {
    if dtype != DType::BF16 || shape != [n, k] {
        return Err(MtpError::UnexpectedTensor);
    }
    Ok(())
}
