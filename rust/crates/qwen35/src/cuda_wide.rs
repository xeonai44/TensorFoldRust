//! A widened dense MLP: preserve the base codes and read the exact saved
//! pocket. Credit @ZackSample #911.
//!
//! Port of `zig/src/families/qwen3_5/cuda_wide.zig` (42 lines), its host
//! `base` and `read` helpers and upstream's `base` walk.

use std::fmt;

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::safetensors::{DType, Tensor};
use tensorfold_living::affine;

/// Why the widening read refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A tensor's dtype or shape, or the stride, is not the expected one
    /// (upstream `error.UnexpectedTensor`).
    UnexpectedTensor,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("UnexpectedTensor")
    }
}

impl std::error::Error for Error {}

/// Preserve each base row's byte prefix, including separate affine groups in
/// the down projection.
///
/// Upstream: `cuda_wide.zig:5  pub fn base`.
///
/// # Errors
/// A zero stride, a kept width past the stride, a byte length that does not
/// fill the rows, or fewer rows than asked.
pub fn base(bytes: &[u8], rows: usize, stride: usize, kept: usize) -> Result<Vec<u8>, Error> {
    if stride == 0
        || kept > stride
        || rows == 0
        || bytes.len() % stride != 0
        || bytes.len() / stride < rows
    {
        return Err(Error::UnexpectedTensor);
    }
    let mut out = vec![0u8; rows * kept];
    for row in 0..rows {
        out[row * kept..][..kept].copy_from_slice(&bytes[row * stride..][..kept]);
    }
    Ok(out)
}

fn value(ts: &[Tensor<'_>], width: usize, row: usize, col: usize) -> f32 {
    let at_w = (row * width + col) / 8 * 4;
    let w = u32::from_le_bytes([
        ts[0].data[at_w],
        ts[0].data[at_w + 1],
        ts[0].data[at_w + 2],
        ts[0].data[at_w + 3],
    ]);
    let i = (row * width + col) / 64;
    let scale = affine::f32of(u16::from_le_bytes([
        ts[1].data[i * 2],
        ts[1].data[i * 2 + 1],
    ]));
    let bias = affine::f32of(u16::from_le_bytes([
        ts[2].data[i * 2],
        ts[2].data[i * 2 + 1],
    ]));
    scale * ((w >> (4 * (col % 8))) & 15) as f32 + bias
}

/// Read the learned rows (`n < na`, same `ka == k`) or learned transposed
/// columns (`na == n`, `k < ka`) of one saved affine projection into `extra`.
///
/// Upstream: `cuda_wide.zig:20  pub fn read`.
///
/// # Errors
/// A missing tensor, a tensor that does not carry the expected dtype or
/// shape, or an extent that is not one of the widened shapes.
pub fn read(
    ck: &Checkpoint,
    prefix: &str,
    name: &str,
    n: usize,
    k: usize,
    extra: &mut [f32],
) -> Result<(), Error> {
    let mut ts: Vec<Tensor<'_>> = Vec::with_capacity(3);
    for suffix in ["weight", "scales", "biases"] {
        ts.push(
            ck.get(&format!("{prefix}{name}.{suffix}"))
                .map_err(|_| Error::UnexpectedTensor)?,
        );
    }
    let na = *ts[0].shape.first().ok_or(Error::UnexpectedTensor)?;
    let ka = *ts[0].shape.get(1).ok_or(Error::UnexpectedTensor)? * 8;
    if !ts[0].is(DType::U32, &[na, ka / 8])
        || !ts[1].is(DType::BF16, &[na, ka / 64])
        || !ts[2].is(DType::BF16, &[na, ka / 64])
        || n > na
        || k > ka
        || ka % 64 != 0
    {
        return Err(Error::UnexpectedTensor);
    }
    if na > n && ka == k && extra.len() == (na - n) * k {
        for row in n..na {
            for col in 0..k {
                extra[(row - n) * k + col] = value(&ts, ka, row, col);
            }
        }
        Ok(())
    } else if na == n && ka > k && extra.len() == (ka - k) * n {
        for row in 0..n {
            for col in k..ka {
                extra[(col - k) * n + row] = value(&ts, ka, row, col);
            }
        }
        Ok(())
    } else {
        Err(Error::UnexpectedTensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_wide.zig:34  test "widened down projection keeps every
    /// base group byte for byte across row strides"`.
    #[test]
    fn widened_down_projection_keeps_every_base_group_byte_for_byte() {
        let bytes = [1u8, 2, 3, 4, 90, 91, 5, 6, 7, 8, 92, 93];
        let out = base(&bytes, 2, 6, 4).unwrap();
        assert_eq!(&out, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
