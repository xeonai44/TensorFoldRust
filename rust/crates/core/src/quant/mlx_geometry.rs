//! Checked affine storage geometry shared by host readers and backend
//! views; no numeric conversion.
//!
//! Port of `zig/src/core/quant/mlx_geometry.zig` (62 lines). Upstream's
//! `anytype` tensors are the [`Storage`] trait: a host [`Tensor`] whose
//! bytes are exact, or an uploaded [`Buf`] whose allocation may be larger
//! than the declared tensor.

use crate::quant::convert;
use crate::quant::types::{self, Buf, DType};
use tensorfold_safetensors::Tensor;

/// The geometry's one refusal (upstream's `error.UnexpectedTensor`).
pub type Error = types::Error;

/// A projection's checked shape (upstream mlx_geometry.zig:7 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub n: u32,
    pub k: u32,
    pub elements: usize,
}

/// A tensor-like value the geometry checks: its rank, dtype, shape and
/// stored length.
pub trait Storage {
    fn rank(&self) -> usize;
    fn dtype(&self) -> DType;
    fn shape(&self) -> &[usize];
    /// The stored bytes' length.
    fn length(&self) -> usize;
    /// Whether the length must equal the declared extent exactly (a host
    /// tensor) or may exceed it (an uploaded buffer's allocation).
    fn exact_length(&self) -> bool;
}

impl Storage for Tensor<'_> {
    fn rank(&self) -> usize {
        self.shape.len()
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        self.shape
    }
    fn length(&self) -> usize {
        self.data.len()
    }
    fn exact_length(&self) -> bool {
        true
    }
}

impl Storage for Buf {
    fn rank(&self) -> usize {
        self.rank as usize
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape[..self.rank as usize]
    }
    fn length(&self) -> usize {
        self.len
    }
    fn exact_length(&self) -> bool {
        false
    }
}

/// A checked product (upstream mlx_geometry.zig:9 product).
pub fn product(x: usize, y: usize) -> Result<usize, Error> {
    x.checked_mul(y).ok_or(Error::UnexpectedTensor)
}

/// The storage has `rank` dims, none empty, and at least the declared bytes
/// (exactly, for a host tensor) (upstream mlx_geometry.zig:18 storage).
fn storage(t: &impl Storage, rank: usize) -> Result<(), Error> {
    if t.rank() != rank {
        return Err(Error::UnexpectedTensor);
    }
    let mut bytes = t.dtype().size();
    for dim in &t.shape()[..rank] {
        if *dim == 0 {
            return Err(Error::UnexpectedTensor);
        }
        bytes = product(bytes, *dim)?;
    }
    if t.length() < bytes {
        return Err(Error::UnexpectedTensor);
    }
    if t.exact_length() && t.length() != bytes {
        return Err(Error::UnexpectedTensor);
    }
    Ok(())
}

/// A projection \[N,K\] or expert stack \[E,N,K\]; the backend addresses each
/// projection with u32 dimensions (upstream mlx_geometry.zig:30 shape).
pub fn shape(
    words: &impl Storage,
    scales: &impl Storage,
    biases: &impl Storage,
    bits: usize,
    group: usize,
    stacked: bool,
) -> Result<Shape, Error> {
    if ![2usize, 3, 4, 5, 6, 8].contains(&bits) || ![32usize, 64, 128].contains(&group) {
        return Err(Error::UnexpectedTensor);
    }
    scalar_shape(words, scales, biases, bits, group, stacked)
}

/// The scalar oracle also decodes 7-bit codes and small groups; these are
/// not admitted device formats (upstream mlx_geometry.zig:37 scalarShape).
pub fn scalar_shape(
    words: &impl Storage,
    scales: &impl Storage,
    biases: &impl Storage,
    bits: usize,
    group: usize,
    stacked: bool,
) -> Result<Shape, Error> {
    if !(2..=8).contains(&bits) || group == 0 {
        return Err(Error::UnexpectedTensor);
    }
    let lead = usize::from(stacked);
    let rank = lead + 2;
    if words.dtype() != DType::I32 && words.dtype() != DType::U32 {
        return Err(Error::UnexpectedTensor);
    }
    if !convert::is_float(scales.dtype()) || !convert::is_float(biases.dtype()) {
        return Err(Error::UnexpectedTensor);
    }
    storage(words, rank)?;
    storage(scales, rank)?;
    storage(biases, rank)?;
    if scales.shape()[..rank] != biases.shape()[..rank]
        || words.shape()[..lead + 1] != scales.shape()[..lead + 1]
    {
        return Err(Error::UnexpectedTensor);
    }
    let k = product(scales.shape()[lead + 1], group)?;
    let packed_bits = product(k, bits)?;
    if packed_bits % 32 != 0 || words.shape()[lead + 1] != packed_bits / 32 {
        return Err(Error::UnexpectedTensor);
    }
    let n = u32::try_from(words.shape()[lead]).map_err(|_| Error::UnexpectedTensor)?;
    let columns = u32::try_from(k).map_err(|_| Error::UnexpectedTensor)?;
    let rows = product(if stacked { words.shape()[0] } else { 1 }, n as usize)?;
    Ok(Shape {
        n,
        k: columns,
        elements: product(rows, k)?,
    })
}

/// No wrapping address range may be handed to a device kernel (upstream
/// mlx_geometry.zig:59 address).
pub fn address(buffer: Buf) -> Result<(), Error> {
    if buffer.ptr == 0 {
        return Err(Error::UnexpectedTensor);
    }
    buffer
        .ptr
        .checked_add(buffer.len as u64)
        .ok_or(Error::UnexpectedTensor)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_geometry_checks_ranks_shapes_and_words() {
        // upstream carries no test in the file; the walk pins the checks
        let words = Tensor {
            dtype: DType::U32,
            shape: &[4, 8],
            data: &[0u8; 4 * 8 * 4],
        };
        let tables = Tensor {
            dtype: DType::BF16,
            shape: &[4, 1],
            data: &[0u8; 8],
        };
        // 8 words x 32 bits = 256 bits over K = 32: 8-bit codes in groups of 32
        let got = shape(&words, &tables, &tables, 8, 32, false).unwrap();
        assert_eq!(got, Shape { n: 4, k: 32, elements: 128 });
        // the scalar oracle admits smaller groups the device format does not
        let scalar_tables = Tensor {
            dtype: DType::BF16,
            shape: &[4, 2],
            data: &[0u8; 4 * 2 * 2],
        };
        assert_eq!(shape(&words, &scalar_tables, &scalar_tables, 8, 16, false), Err(Error::UnexpectedTensor));
        assert_eq!(scalar_shape(&words, &scalar_tables, &scalar_tables, 8, 16, false).map(|s| s.k), Ok(32));
        // an empty scale dim refuses
        let empty = Tensor {
            dtype: DType::BF16,
            shape: &[0, 2],
            data: &[],
        };
        assert_eq!(shape(&words, &empty, &tables, 8, 32, false), Err(Error::UnexpectedTensor));
        // a wrong words dtype refuses
        let bad = Tensor {
            dtype: DType::BF16,
            shape: &[4, 8],
            data: &[0u8; 4 * 8 * 2],
        };
        assert_eq!(shape(&bad, &tables, &tables, 8, 32, false), Err(Error::UnexpectedTensor));
        // a device buffer's larger allocation is admitted; a host tensor's is not
        let buf = Buf {
            ptr: 1024,
            len: 4 * 2 * 2 + 16,
            dtype: DType::BF16,
            rank: 2,
            shape: [4, 2, 1, 1, 1],
        };
        assert_eq!(scale_ok(&buf), Ok(()));
        let exact = Tensor {
            dtype: DType::BF16,
            shape: &[4, 2],
            data: &[0u8; 4 * 2 * 2 + 16],
        };
        assert_eq!(storage(&exact, 2), Err(Error::UnexpectedTensor));
        // the address gate
        assert_eq!(address(buf), Ok(()));
        assert_eq!(address(Buf { ptr: 0, ..buf }), Err(Error::UnexpectedTensor));
        assert_eq!(address(Buf { ptr: u64::MAX, ..buf }), Err(Error::UnexpectedTensor));
    }

    fn scale_ok(b: &Buf) -> Result<(), Error> {
        storage(b, 2)
    }
}
