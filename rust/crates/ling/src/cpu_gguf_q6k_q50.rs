//! Exact Q6_K and Q5_0 rows: each dot keeps the eight-lane FMA order of the
//! scalar reference, bit for bit.
//!
//! Port of `zig/src/families/ling/cpu_gguf_q6k_q50.zig` (363 lines). The
//! fused block decode is shared with [`crate::cpu_gguf_rows::project_quant_range`].

use crate::cpu_gguf_rows::{self, Error};

/// Upstream: `cpu_gguf_q6k_q50.zig:27  pub fn projectQ6KRange`.
///
/// # Errors
/// The block decoder's refusals (callers validate the tensor first).
#[allow(clippy::too_many_arguments)]
pub fn project_q6k_range(
    bytes: &[u8],
    input: &[f32],
    output: &mut [f32],
    count: usize,
    width: usize,
    n: usize,
    rounded: bool,
    lo: usize,
    hi: usize,
) -> Result<(), Error> {
    cpu_gguf_rows::project_quant_range(
        tensorfold_core::gguf::TensorKind::Q6K,
        bytes,
        input,
        output,
        count,
        width,
        n,
        rounded,
        lo,
        hi,
    )
}

/// Upstream: `cpu_gguf_q6k_q50.zig:206  pub fn projectQ50Range`.
///
/// # Errors
/// The block decoder's refusals (callers validate the tensor first).
#[allow(clippy::too_many_arguments)]
pub fn project_q50_range(
    bytes: &[u8],
    input: &[f32],
    output: &mut [f32],
    count: usize,
    width: usize,
    n: usize,
    rounded: bool,
    lo: usize,
    hi: usize,
) -> Result<(), Error> {
    cpu_gguf_rows::project_quant_range(
        tensorfold_core::gguf::TensorKind::Q5_0,
        bytes,
        input,
        output,
        count,
        width,
        n,
        rounded,
        lo,
        hi,
    )
}
