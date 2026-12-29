//! Optional vocabulary-column partitioning: each rank retains the checkpoint
//! bits for its own output rows.
//!
//! Port of `zig/src/families/flashnext/cuda_head.zig` (69 lines). The two
//! inline upstream walks are mirrored below. Labelled adaptation: upstream returns a
//! borrowed `Tensor` with its shape mutated in place; Rust's `Tensor` borrows
//! a fixed `&[usize]` shape, so `shard` returns an owned-shape
//! [`ShardedTensor`] whose `as_tensor` yields a borrowed `Tensor`.

use tensorfold_core::environment;
use tensorfold_core::environment_read;
use tensorfold_safetensors::{DType, Tensor};

const NAME: &str = "TF_FLASHNEXT_SHARD_HEAD";

/// TF_FLASHNEXT_SHARD_HEAD: unset, blank or 0 keeps the whole output head on
/// each rank, 1 keeps only its half.
///
/// Upstream: `cuda_head.zig:7  pub fn setting`.
///
/// # Errors
/// [`environment::Error`] for malformed text.
pub fn setting(value: Option<&str>) -> Result<bool, environment::Error> {
    environment_read::value::<bool>(NAME, value, false)
}

/// The setting from the process environment.
///
/// Upstream: `cuda_head.zig:11  pub fn enabled`.
///
/// # Errors
/// [`environment::Error`] for malformed text.
pub fn enabled() -> Result<bool, environment::Error> {
    environment_read::read::<bool>(NAME, false)
}

/// The module's refusals (upstream's inline error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHeadSharding,
    UnexpectedTensor,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadHeadSharding => "BadHeadSharding",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// One rank's BF16 slice of a vocabulary head: rank 2 with an owned shape.
///
/// Upstream returns `core.safetensors.Tensor`; the Rust `Tensor` borrows its
/// shape, so the shard owns the two-element shape and lends it through
/// [`ShardedTensor::as_tensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardedTensor<'a> {
    pub dtype: DType,
    pub shape: [usize; 2],
    pub data: &'a [u8],
}

impl<'a> ShardedTensor<'a> {
    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    #[must_use]
    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }

    #[must_use]
    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape.as_slice() == shape
    }

    /// The same tensor as the shared borrowed-shape `Tensor`.
    #[must_use]
    pub fn as_tensor(&self) -> Tensor<'_> {
        Tensor {
            dtype: self.dtype,
            shape: &self.shape,
            data: self.data,
        }
    }
}

/// One rank's half of a rank-2 BF16 vocabulary head, rows in global
/// vocabulary order.
///
/// Upstream: `cuda_head.zig:15  pub fn shard`.
///
/// # Errors
/// [`Error::BadHeadSharding`] for any world but 2, a rank outside the world,
/// a non-rank-2 or non-BF16 tensor, an empty head or a row count not a
/// multiple of 256; [`Error::UnexpectedTensor`] when the byte length disagrees
/// with the shape; [`Error::Overflow`] when the byte count overflows.
pub fn shard<'a>(
    t: &Tensor<'a>,
    world: usize,
    rank: usize,
) -> Result<ShardedTensor<'a>, Error> {
    if world != 2
        || rank >= world
        || t.rank() != 2
        || t.dtype != DType::BF16
        || t.dim(0) == 0
        || t.dim(0) % 256 != 0
    {
        return Err(Error::BadHeadSharding);
    }
    let bytes = t
        .dim(0)
        .checked_mul(t.dim(1))
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::Overflow)?;
    if t.data.len() != bytes {
        return Err(Error::UnexpectedTensor);
    }
    let part = bytes / world;
    let start = rank * part;
    Ok(ShardedTensor {
        dtype: t.dtype,
        shape: [t.dim(0) / world, t.dim(1)],
        data: &t.data[start..start + part],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Restores the unset variable when the process-environment walk ends.
    struct Unset;

    impl Drop for Unset {
        fn drop(&mut self) {
            // SAFETY: single test accesses TF_FLASHNEXT_SHARD_HEAD; the
            // variable is restored to unset on exit as upstream's defer does.
            unsafe { std::env::remove_var(NAME) };
        }
    }

    /// Mirrors `cuda_head.zig:26  test "head partitions preserve every BF16 byte in global vocabulary order"`.
    #[test]
    fn head_partitions_preserve_every_bf16_byte_in_global_vocabulary_order() {
        let mut bytes = vec![0u8; 256 * 64 * 2];
        for (i, v) in bytes.iter_mut().enumerate() {
            *v = (i * 17 + i / 251) as u8;
        }
        let t = Tensor {
            dtype: DType::BF16,
            shape: &[256, 64],
            data: &bytes,
        };
        let a = shard(&t, 2, 0).unwrap();
        let b = shard(&t, 2, 1).unwrap();
        assert_eq!(128, a.dim(0));
        assert_eq!(&bytes[..bytes.len() / 2], a.data);
        assert_eq!(&bytes[bytes.len() / 2..], b.data);
        assert_eq!(Err(Error::BadHeadSharding), shard(&t, 1, 0));
        assert_eq!(Err(Error::BadHeadSharding), shard(&t, 2, 2));
        let bad = Tensor {
            dtype: DType::BF16,
            shape: &[255, 64],
            data: &bytes,
        };
        assert_eq!(Err(Error::BadHeadSharding), shard(&bad, 2, 0));
        let bad = Tensor {
            dtype: DType::BF16,
            shape: &[256, 64],
            data: &bytes[1..],
        };
        assert_eq!(Err(Error::UnexpectedTensor), shard(&bad, 2, 0));
        assert!(!setting(None).unwrap());
        assert!(!setting(Some("0")).unwrap());
        assert!(setting(Some("1")).unwrap());
        // an empty or whitespace-only value is unset, so it keeps the default off, as every other setting here does
        assert!(!setting(Some("")).unwrap());
        assert!(!setting(Some(" \t")).unwrap());
        assert_eq!(Err(environment::Error), setting(Some("2")));
        assert_eq!(Err(environment::Error), setting(Some("on")));
    }

    /// Mirrors `cuda_head.zig:53  test "head split: the production reader takes its own environment, blank as unset and junk refused"`.
    #[test]
    fn head_split_the_production_reader_takes_its_own_environment_blank_as_unset_and_junk_refused() {
        let _unset = Unset;
        // SAFETY: this is the only test touching TF_FLASHNEXT_SHARD_HEAD; the
        // Unset guard restores the variable at exit.
        unsafe {
            std::env::remove_var(NAME);
        }
        assert!(!enabled().unwrap());
        // SAFETY: same single-variable test scope as above.
        unsafe {
            std::env::set_var(NAME, "1");
        }
        assert!(enabled().unwrap());
        // SAFETY: same single-variable test scope as above.
        unsafe {
            std::env::set_var(NAME, "0");
        }
        assert!(!enabled().unwrap());
        // SAFETY: same single-variable test scope as above.
        unsafe {
            std::env::set_var(NAME, "");
        }
        assert!(!enabled().unwrap());
        // SAFETY: same single-variable test scope as above.
        unsafe {
            std::env::set_var(NAME, " \t");
        }
        assert!(!enabled().unwrap());
        // SAFETY: same single-variable test scope as above.
        unsafe {
            std::env::set_var(NAME, "on");
        }
        assert_eq!(Err(environment::Error), enabled());
        assert_eq!(Err(environment::Error), setting(Some("2")));
    }
}
