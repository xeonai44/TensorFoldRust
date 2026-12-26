//! A GLM-5.3-Flash projection as its checkpoint stores it: bf16 through the
//! glue's matmuls.
//!
//! Port of the host dispatch of `zig/src/families/glm/cuda_proj.zig` (lines
//! 1-50): the BF16 arm reaches [`crate::cuda_b16::matmul`]; the format arms
//! (EXL3, FP8, TFQ) stay device-bound.

use crate::cuda_b16;
use crate::cuda_glue::{GlueError, Set};

/// A rank's projection as stored: BF16, or a device-bound format arm.
///
/// Upstream: `cuda_proj.zig:7  pub const Proj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Bf16(u64),
}

/// Whether the projection is the BF16 arm (`proj == .bf16`).
#[must_use]
pub fn is_bf16(p: Proj) -> bool {
    matches!(p, Proj::Bf16(_))
}

/// The pointer of a BF16 projection, when it is one.
#[must_use]
pub fn bf16_ptr(p: Proj) -> Option<u64> {
    match p {
        Proj::Bf16(w) => Some(w),
    }
}

/// x [m][k] (rows `x_stride` apart) by `w` into out [m][n]: bf16, or fp32
/// with `wide`; `part` the bf16 path's slices.
///
/// Upstream: `cuda_proj.zig:20  pub fn matmul`.
///
/// # Errors
/// The wrapped B16/mm refusal.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    set: &Set<'_>,
    w: Proj,
    x: u64,
    x_stride: usize,
    out: u64,
    part: u64,
    m: usize,
    n: usize,
    k: usize,
    wide: bool,
) -> Result<(), GlueError> {
    match w {
        Proj::Bf16(p) => cuda_b16::matmul(set, x, x_stride, p, out, part, m, n, k, wide),
    }
}
