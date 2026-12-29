//! Borrowed target resources let the existing DFlash2 graph serve another
//! family without another draft runtime.
//!
//! Host-portable slice of `zig/src/families/qwen27/dflash/runtime_target.zig`
//! (:20-26 `wordView` and its walk :31-40). The GPU `Target` record and its
//! `qwen` constructor stay with the port's macos-gated runtime; this module
//! carries the byte-packed affine embedding word view.
//!
//! Adaptation labelled in code: Zig's `checkpoint.Tensor` owns a fixed
//! `shape: [5]usize` array, so `wordView` mutates a copy in place; the port's
//! `safetensors::Tensor` borrows its shape slice, so the narrowed `[rows,
//! cols / 4]` shape is leaked once per call (the graph loader already leaks
//! per-tensor shapes for the target's `'static` keep-open form). No unsafe.

use tensorfold_safetensors::DType;

use crate::checkpoint::{Error, Tensor};

/// A byte-packed affine embedding viewed as the same aligned u32 words
/// (upstream `runtime_target.zig:20 wordView`).
///
/// # Errors
/// [`Error::ProjectionShape`] for a non-rank-2 shape, a column count not
/// divisible by four, or a data pointer not 4-byte aligned.
pub fn word_view<'a>(t: Tensor<'a>) -> Result<Tensor<'a>, Error> {
    if t.dtype != DType::U8 {
        return Ok(t);
    }
    if t.shape.len() != 2 || t.shape[1] % 4 != 0 || (t.data.as_ptr() as usize) % 4 != 0 {
        return Err(Error::ProjectionShape);
    }
    let shape: &'a [usize] = Box::leak(vec![t.shape[0], t.shape[1] / 4].into_boxed_slice());
    Ok(Tensor {
        dtype: DType::U32,
        shape,
        data: t.data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream `runtime_target.zig:31`: Flint DFlash2 byte-packed affine
    /// embedding borrows the same aligned words.
    #[test]
    fn flint_dflash2_byte_packed_affine_embedding_borrows_the_same_aligned_words() {
        #[repr(align(4))]
        struct Aligned([u8; 256]);
        let bytes = Aligned([0xa5; 256]);
        let shape = [2usize, 128];
        let t = Tensor {
            dtype: DType::U8,
            shape: &shape,
            data: &bytes.0,
        };
        let ptr = t.data.as_ptr();
        let len = t.data.len();
        let words = word_view(t).unwrap();
        assert_eq!(DType::U32, words.dtype);
        assert_eq!(32, words.shape[1]);
        assert_eq!(ptr, words.data.as_ptr());
        assert_eq!(len, words.data.len());
        let bad = Tensor {
            dtype: DType::U8,
            shape: &[2usize, 127],
            data: &bytes.0,
        };
        assert!(matches!(word_view(bad), Err(Error::ProjectionShape)));
    }

    /// Port-added: non-byte dtypes pass through unchanged, and misaligned or
    /// non-rank-2 byte tensors refuse as upstream's checks do.
    #[test]
    fn non_u8_passes_through_and_misaligned_or_wrong_rank_refuses() {
        let data = vec![0u8; 64];
        let shape = [2usize, 16];
        let bf16 = Tensor {
            dtype: DType::BF16,
            shape: &shape,
            data: &data,
        };
        let same = word_view(bf16).unwrap();
        assert_eq!(DType::BF16, same.dtype);
        assert_eq!(&shape, same.shape);

        let rank3 = Tensor {
            dtype: DType::U8,
            shape: &[1usize, 2, 16],
            data: &data[..32],
        };
        assert!(matches!(word_view(rank3), Err(Error::ProjectionShape)));

        let misaligned = Tensor {
            dtype: DType::U8,
            shape: &shape,
            data: &data[1..],
        };
        assert!(matches!(word_view(misaligned), Err(Error::ProjectionShape)));
    }
}
