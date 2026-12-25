//! The family's Metal kernels under the kernel contract: their names and the
//! roll call.
//!
//! Port of the host contract portion of `zig/src/families/ricursive/contracts.zig`
//! (ripple, sliding_ring, name lists, `requireComplete`). Kernel sources and
//! pipeline compilation need Metal and are not part of this slice.

use crate::config;

/// Ripple-65B, the family's one qualified checkpoint.
pub const RIPPLE: config::Qualified = config::QUALIFIED[0];
/// The engine's sliding ring for a stream past it (state.ring at any long capacity).
pub const SLIDING_RING: usize = 3072;

pub const GLUE_NAMES: [&str; 6] = [
    "rc_embed",
    "rc_add_norm",
    "rc_prep",
    "rc_gate",
    "rc_silu_clamp",
    "rc_decode_vec",
];
pub const LLAMA_NAMES: [&str; 8] = [
    "ll_matvec_1",
    "ll_matvec_2",
    "ll_matvec_4",
    "ll_matvec_8",
    "ll_matvec_16",
    "ll_matvec_32",
    "ll_merge_vec",
    "ll_argmax",
];
pub const GEMM_NAMES: [&str; 4] = ["ll_gemm_00", "ll_gemm_01", "ll_gemm_10", "ll_gemm_11"];
pub const ATTENTION_NAME: &str = "rc_prompt_attention";
pub const SAMPLE_NAME: &str = "tf_sample_full";
pub const FP4_NAMES: [&str; 7] = [
    "rc_fp4_matvec_1",
    "rc_fp4_matvec_2",
    "rc_fp4_matvec_4",
    "rc_fp4_matvec_8",
    "rc_fp4_matvec_16",
    "rc_fp4_matvec_32",
    "rc_fp4_dequant",
];
pub const FP4_GEMM_NAMES: [&str; 4] = [
    "rc_fp4_gemm_00",
    "rc_fp4_gemm_01",
    "rc_fp4_gemm_10",
    "rc_fp4_gemm_11",
];
/// dflash2.metal's pipelines: the target's tap (model.zig's setTaps), then the drafter's (dflash2.zig's).
pub const DFLASH2_NAMES: [&str; 10] = [
    "rc_tap",
    "rc_df_norm",
    "rc_df_norm16",
    "rc_df_embed",
    "rc_df_prep",
    "rc_df_conv",
    "rc_df_silu",
    "rc_df_vec",
    "rc_df_topk",
    "rc_df_walk",
];

/// Every pipeline the family builds: glue, llama's row kernels and GEMMs,
/// attention, the draw, NVFP4's and DFlash2's.
pub const PIPELINES: usize = GLUE_NAMES.len()
    + LLAMA_NAMES.len()
    + GEMM_NAMES.len()
    + 2
    + FP4_NAMES.len()
    + FP4_GEMM_NAMES.len()
    + DFLASH2_NAMES.len();

/// Every pipeline the family runs appears among the registrations' functions.
///
/// Upstream: `contracts.zig:66  pub fn requireComplete`.
///
/// # Errors
/// `IncompleteRicursiveContract` when a name is missing.
pub fn require_complete(functions: &[&str]) -> Result<(), ContractError> {
    for list in [
        &GLUE_NAMES[..],
        &LLAMA_NAMES[..],
        &GEMM_NAMES[..],
        &[ATTENTION_NAME, SAMPLE_NAME][..],
        &FP4_NAMES[..],
        &FP4_GEMM_NAMES[..],
        &DFLASH2_NAMES[..],
    ] {
        for name in list {
            if !functions.contains(name) {
                return Err(ContractError::IncompleteRicursiveContract);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractError {
    IncompleteRicursiveContract,
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IncompleteRicursiveContract")
    }
}

impl std::error::Error for ContractError {}

/// Every pipeline name in registration order (the contract's full roll call).
#[must_use]
pub fn all_names() -> Vec<&'static str> {
    let mut out = Vec::new();
    for list in [
        &GLUE_NAMES[..],
        &LLAMA_NAMES[..],
        &GEMM_NAMES[..],
        &[ATTENTION_NAME, SAMPLE_NAME][..],
        &FP4_NAMES[..],
        &FP4_GEMM_NAMES[..],
        &DFLASH2_NAMES[..],
    ] {
        out.extend_from_slice(list);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `contracts.zig:87  test "ricursive contracts: the roll call wants every pipeline"`.
    #[test]
    fn ricursive_contracts_the_roll_call_wants_every_pipeline() {
        let all = all_names();
        assert_eq!(all.len(), PIPELINES);
        require_complete(&all).unwrap();
        assert_eq!(
            require_complete(&all[1..]),
            Err(ContractError::IncompleteRicursiveContract)
        );
        assert_eq!(SLIDING_RING, 3072);
    }
}
