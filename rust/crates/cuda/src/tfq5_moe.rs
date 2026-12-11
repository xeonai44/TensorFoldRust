//! CUDA TFQ5 MoE: the activation scratch rule.
//!
//! Port of `zig/src/cuda/tfq5_moe.zig` (421 lines), the host record so far:
//! `ActScratch`. The layer upload and the launches follow.

use tensorfold_core::tfq5_format::Error;

/// Why a scratch query fails: the geometry's, or no reserved scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchError {
    Tfq5(Error),
    Tfq5ScratchNotReserved,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScratchError::Tfq5(e) => e.fmt(f),
            ScratchError::Tfq5ScratchNotReserved => f.write_str("Tfq5ScratchNotReserved"),
        }
    }
}

impl std::error::Error for ScratchError {}

impl From<Error> for ScratchError {
    fn from(e: Error) -> Self {
        ScratchError::Tfq5(e)
    }
}

/// The reserved MoE activation scratch (tfq5_moe.zig:310 ActScratch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActScratch {
    pub ptr: u64,
    pub elements: usize,
    pub fp32: bool,
}

impl ActScratch {
    /// Whole rows the scratch holds for `top` picks by `intermediate`
    /// (tfq5_moe.zig:314 rowCapacity).
    ///
    /// # Errors
    /// [`Error::InvalidTfq5Geometry`] for a zero pick or width, or
    /// [`ScratchError::Tfq5ScratchNotReserved`] when no row fits.
    pub fn row_capacity(&self, top: u32, intermediate: usize) -> Result<usize, ScratchError> {
        if top == 0 || intermediate == 0 {
            return Err(ScratchError::Tfq5(Error::InvalidTfq5Geometry));
        }
        let per_row = (top as usize)
            .checked_mul(intermediate)
            .ok_or(ScratchError::Tfq5(Error::Tfq5Overflow))?;
        let capacity = self.elements / per_row;
        if capacity == 0 {
            return Err(ScratchError::Tfq5ScratchNotReserved);
        }
        Ok(capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's own walk (tfq5_moe.zig:500): the staging capacity is the
    /// actual reserved element count, not the requested rows.
    #[test]
    fn expert_row_chunks_use_the_actual_staging_capacity() {
        let mut scratch = ActScratch {
            ptr: 0,
            elements: 4095,
            fp32: false,
        };
        assert_eq!(
            scratch.row_capacity(8, 512),
            Err(ScratchError::Tfq5ScratchNotReserved)
        );
        scratch.elements = 8191;
        assert_eq!(scratch.row_capacity(8, 512), Ok(1));
        scratch.elements = 8192;
        assert_eq!(scratch.row_capacity(8, 512), Ok(2));
        assert_eq!(
            scratch.row_capacity(0, 512),
            Err(ScratchError::Tfq5(Error::InvalidTfq5Geometry))
        );
    }
}
