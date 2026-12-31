//! Validate every advertised axis and byte extent before fixed-layout readers use
//! checkpoint storage.
//!
//! Port of `zig/src/families/step5/tensor_shape.zig` (8 lines): the core
//! `mlx_affine.require` check under Step-5's `UnexpectedStep5Tensor` error.

use tensorfold_core::quant::mlx_affine;
use tensorfold_core::quant::mlx_geometry::Storage;
use tensorfold_safetensors::dtype::DType;

use crate::vision_host::TensorInfo;

/// Step-5's single tensor-shape refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnexpectedStep5Tensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnexpectedStep5Tensor")
    }
}

impl std::error::Error for Error {}

impl Storage for TensorInfo {
    fn rank(&self) -> usize {
        self.shape.len()
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn length(&self) -> usize {
        self.bytes
    }

    fn exact_length(&self) -> bool {
        true
    }
}

/// `t` is `dtype` with exactly `dims`, its bytes those dims' extent, under
/// Step-5's error.
///
/// Upstream: `tensor_shape.zig:6  pub fn require`.
///
/// # Errors
/// [`Error::UnexpectedStep5Tensor`] on a dtype, rank, shape, extent, zero
/// dimension or byte-overflow mismatch.
pub fn require<T: Storage>(t: &T, dtype: DType, dims: &[usize]) -> Result<(), Error> {
    mlx_affine::require(t, dtype, dims).map_err(|_| Error::UnexpectedStep5Tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(dtype: DType, shape: &[usize]) -> TensorInfo {
        let mut bytes = dtype.size();
        for &d in shape {
            bytes *= d;
        }
        TensorInfo {
            dtype,
            shape: shape.to_vec(),
            bytes,
        }
    }

    /// Port-added: an exact bf16/f32 shape passes and every axis, dtype or
    /// byte-extent mismatch is refused.
    #[test]
    fn require_admits_exact_shapes_and_refuses_mismatches() {
        let bf = info(DType::BF16, &[64, 32]);
        assert_eq!(require(&bf, DType::BF16, &[64, 32]), Ok(()));
        assert_eq!(
            require(&bf, DType::F32, &[64, 32]),
            Err(Error::UnexpectedStep5Tensor)
        );
        assert_eq!(
            require(&bf, DType::BF16, &[32, 64]),
            Err(Error::UnexpectedStep5Tensor)
        );
        assert_eq!(
            require(&bf, DType::BF16, &[64, 32, 1]),
            Err(Error::UnexpectedStep5Tensor)
        );
        let mut short = bf.clone();
        short.bytes -= 2;
        assert_eq!(
            require(&short, DType::BF16, &[64, 32]),
            Err(Error::UnexpectedStep5Tensor)
        );
        let f32s = info(DType::F32, &[3]);
        assert_eq!(require(&f32s, DType::F32, &[3]), Ok(()));
    }

    /// Port-added: zero dimensions and overflow are refused, mirroring
    /// `mlx_affine.require`'s core rules.
    #[test]
    fn require_refuses_zero_dimensions_and_byte_overflow() {
        let zero = info(DType::BF16, &[0, 4]);
        assert_eq!(
            require(&zero, DType::BF16, &[0, 4]),
            Err(Error::UnexpectedStep5Tensor)
        );
        let huge = TensorInfo {
            dtype: DType::F32,
            shape: vec![usize::MAX, 4],
            bytes: 0,
        };
        assert_eq!(
            require(&huge, DType::F32, &[usize::MAX, 4]),
            Err(Error::UnexpectedStep5Tensor)
        );
    }
}
