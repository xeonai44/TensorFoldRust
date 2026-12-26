//! Exact Q4_K rows: each dot keeps the eight-lane FMA order of the scalar
//! reference, so results match it bit for bit.
//!
//! Port of `zig/src/families/ling/cpu_gguf_q4k.zig` (288 lines). The fused
//! block decode is shared with [`crate::cpu_gguf_rows::project_quant_range`],
//! which applies the same eight-lane FMA order over each decoded block.

use crate::cpu_gguf_rows::{self, Error};

/// Upstream: `cpu_gguf_q4k.zig:29  pub fn projectQ4KRange`.
///
/// # Errors
/// The block decoder's refusals (callers validate the tensor first).
#[allow(clippy::too_many_arguments)]
pub fn project_q4k_range(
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
        tensorfold_core::gguf::TensorKind::Q4K,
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
