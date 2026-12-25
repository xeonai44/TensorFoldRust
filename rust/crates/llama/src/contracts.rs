//! The family's Metal kernels under the kernel contract: the served geometries
//! and the roll call of every pipeline name.
//!
//! Port of the host contract portion of `zig/src/families/llama/contracts.zig`
//! (geometries, names, `requireComplete`). Device availability, kernel source
//! generation and compilation need Metal and are not part of this slice.

/// A served geometry the attention compiles for (the head size is the
/// family's 128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub name: &'static str,
    pub heads: u32,
    pub kv_heads: u32,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
}

/// Nanbeige4.3-33B, the family's first model, and Nanbeige4.1-3B, its drafter.
pub const NANBEIGE43: Geometry = Geometry {
    name: "33B",
    heads: 56,
    kv_heads: 8,
    hidden: 7168,
    intermediate: 22016,
    vocab: 166912,
};
pub const NANBEIGE41: Geometry = Geometry {
    name: "3B",
    heads: 20,
    kv_heads: 4,
    hidden: 2560,
    intermediate: 10496,
    vocab: 166144,
};
/// Qwen3 embeddings reuse this forward with their own admission and per-head RMS norms.
pub const QWEN3_06: Geometry = Geometry {
    name: "qwen3-0.6B",
    heads: 16,
    kv_heads: 8,
    hidden: 1024,
    intermediate: 3072,
    vocab: 151669,
};
pub const QWEN3_4: Geometry = Geometry {
    name: "qwen3-4B",
    heads: 32,
    kv_heads: 8,
    hidden: 2560,
    intermediate: 9728,
    vocab: 151665,
};
pub const QWEN3_8: Geometry = Geometry {
    name: "qwen3-8B",
    heads: 32,
    kv_heads: 8,
    hidden: 4096,
    intermediate: 12288,
    vocab: 151665,
};
pub const GEOMETRIES: [Geometry; 5] = [NANBEIGE43, NANBEIGE41, QWEN3_06, QWEN3_4, QWEN3_8];

/// Upstream: `model.zig` glue names (`glue_names`).
pub const GLUE_NAMES: [&str; 23] = [
    "ll_embed",
    "ll_norm",
    "ll_add",
    "ll_add_norm",
    "ll_prep",
    "ll_silu_gu",
    "ll_decode_vec",
    "ll_merge_vec",
    "ll_argmax",
    "ll_matvec_1",
    "ll_matvec_2",
    "ll_matvec_4",
    "ll_matvec_8",
    "ll_matvec_16",
    "ll_matvec_32",
    "ll_q4_matvec_1",
    "ll_q4_matvec_2",
    "ll_q4_matvec_4",
    "ll_q4_matvec_8",
    "ll_q4_matvec_16",
    "ll_q4_matvec_32",
    "ll_q4_dequant",
    "ll_add_qkv_bias",
];
pub const GEMM_NAMES: [&str; 4] = ["ll_gemm_00", "ll_gemm_01", "ll_gemm_10", "ll_gemm_11"];
pub const ATTENTION_NAME: &str = "ll_prompt_attention";
/// Every pipeline the family runs: the glue, the four GEMM forms and the prompt attention.
pub const PIPELINES: usize = GLUE_NAMES.len() + GEMM_NAMES.len() + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractError {
    IncompleteLlamaContract,
}

impl std::fmt::Display for ContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IncompleteLlamaContract")
    }
}

impl std::error::Error for ContractError {}

/// Every pipeline the family runs appears among the registrations' functions.
///
/// Upstream: `contracts.zig:61  pub fn requireComplete`.
///
/// # Errors
/// [`ContractError::IncompleteLlamaContract`] when a name is missing.
pub fn require_complete(functions: &[&str]) -> Result<(), ContractError> {
    for name in GLUE_NAMES
        .iter()
        .chain(GEMM_NAMES.iter())
        .chain(std::iter::once(&ATTENTION_NAME))
    {
        if !functions.contains(name) {
            return Err(ContractError::IncompleteLlamaContract);
        }
    }
    Ok(())
}

/// Every pipeline name in registration order.
#[must_use]
pub fn all_names() -> Vec<&'static str> {
    GLUE_NAMES
        .iter()
        .chain(GEMM_NAMES.iter())
        .chain(std::iter::once(&ATTENTION_NAME))
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `contracts.zig:71  test "llama contracts: the roll call wants every pipeline"`.
    #[test]
    fn llama_contracts_the_roll_call_wants_every_pipeline() {
        let all = all_names();
        assert_eq!(all.len(), PIPELINES);
        require_complete(&all).unwrap();
        assert_eq!(
            require_complete(&all[1..]),
            Err(ContractError::IncompleteLlamaContract)
        );
        assert_eq!(GEOMETRIES[0].name, "33B");
        assert_eq!(GEOMETRIES.len(), 5);
    }
}
