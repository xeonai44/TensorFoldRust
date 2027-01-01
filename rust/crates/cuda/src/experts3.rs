//! CUDA MLX affine-3 experts host surface: the symbol names, dynamic shared
//! memory sizes, block geometry and table byte formulas.
//!
//! Port of the host constants and byte arithmetic of `zig/src/cuda/experts3.zig`
//! (165 lines). Kernel resolution, launch argument packing, occupancy queries
//! and `packInto` are CUDA driver/launch paths and stay device gaps; the
//! upstream `experts3_host_test.zig` walk injects a fake `cuLaunchKernel`
//! through the raw driver and is excluded (fake-driver mock). Its sibling
//! inline geometry walk is mirrored here.

/// Upstream: `experts3.zig:31  pub const words` — uint32 a 3-bit block: a
/// 2-bit plane (128), a 1-bit plane (64), then scales and biases (32).
pub const WORDS: usize = 224;
/// Upstream: `experts3.zig:33  pub const prompt_smem` — M 1: four stages of
/// 736 uint4 (3-bit) over three of 800 (4-bit).
pub const PROMPT_SMEM: u32 = 47104;
/// Upstream: `experts3.zig:34  pub const pair_prompt_smem` — M 2: three stages
/// of 960 uint4 (3-bit) over two of 1088 (4-bit).
pub const PAIR_PROMPT_SMEM: u32 = 46080;

/// Upstream: `experts3.zig:36  pub const symbols`.
pub mod symbols {
    pub const PAIR: &str = "_ZN11tf_experts313expert_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i";
    pub const SPLIT: &str = "_ZN11tf_experts312split_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i";
    pub const DOWN: &str = "_ZN11tf_experts313expert_kernelILi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i";
    pub const PRE_PAIR: &str = "_ZN19tf_experts3_prefill14prefill_kernelILi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i";
    pub const PRE_DOWN: &str = "_ZN19tf_experts3_prefill14prefill_kernelILi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i";
    pub const WIDEN: &str = "tf_experts3_widen";
    pub const PLANES: &str = "tf_experts3_planes";
}

/// Scratch bytes `packInto` needs for `count` experts of `n` by `k`: the
/// widened words, then their 4-bit blocks.
///
/// Upstream: `experts3.zig:141  scratchBytes`.
#[must_use]
pub fn scratch_bytes(count: usize, n: usize, k: usize) -> [usize; 2] {
    [count * n * k / 2, affine4_bytes(count, n, k)]
}

/// Affine-4 block bytes (`experts.zig:246  Affine4Experts.bytes`), kept local
/// because the affine-4 host module is outside this additive port.
fn affine4_bytes(count: usize, n: usize, k: usize) -> usize {
    count * (n / 32) * (k / 64) * 288 * 4
}

/// Bytes of `count` experts' 3-bit blocks for `n` outputs from `k` inputs
/// (`[E][n/32][k/64][224]` int32).
///
/// Upstream: `experts3.zig:146  bytes`.
#[must_use]
pub fn bytes(count: usize, n: usize, k: usize) -> usize {
    count * (n / 32) * (k / 64) * WORDS * 4
}

/// Bytes of `count` experts' 3-bit gate-and-up pair tables
/// (`[E][n/32][k/64][2][224]` int32).
///
/// Upstream: `experts3.zig:151  pairBytes`.
#[must_use]
pub fn pair_bytes(count: usize, n: usize, k: usize) -> usize {
    2 * bytes(count, n, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Affine-4 table bytes, upstream `experts.zig:246`: `288` words a block.
    fn affine4_bytes_reference(count: usize, n: usize, k: usize) -> usize {
        count * (n / 32) * (k / 64) * 288 * 4
    }

    /// Upstream: `experts3.zig:156` "3-bit tables take 224 words a block and
    /// the prompt stages fit the 48 KiB of dynamic shared memory".
    #[test]
    fn three_bit_tables_use_224_words_and_prompt_stages_fit_48k() {
        assert_eq!(bytes(2, 512, 2048), 2 * 16 * 32 * 224 * 4);
        assert_eq!(
            affine4_bytes_reference(3, 2048, 512) * 224,
            bytes(3, 2048, 512) * 288
        );
        const { assert!(PROMPT_SMEM <= 49152 && PAIR_PROMPT_SMEM <= 49152) };
        // affine-4's prompt sizes (experts.zig:160,161): 38400 / 34816.
        const { assert!(PROMPT_SMEM >= 38400 && PAIR_PROMPT_SMEM >= 34816) };
    }

    /// Port-added: pair bytes, `pack_into` scratch sizes and the exact
    /// mangled symbol names the decode/prompt modules resolve.
    #[test]
    fn pair_bytes_scratch_sizes_and_symbols_are_exact() {
        assert_eq!(pair_bytes(2, 64, 128), 2 * 8 * 224 * 4);
        assert_eq!(pair_bytes(2, 64, 128), 2 * bytes(2, 64, 128));
        assert_eq!(
            scratch_bytes(2, 64, 128),
            [2 * 64 * 128 / 2, affine4_bytes(2, 64, 128)]
        );
        assert_eq!(
            symbols::PAIR,
            "_ZN11tf_experts313expert_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i"
        );
        assert_eq!(
            symbols::SPLIT,
            "_ZN11tf_experts312split_kernelILi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i"
        );
        assert_eq!(
            symbols::DOWN,
            "_ZN11tf_experts313expert_kernelILi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i"
        );
        assert_eq!(
            symbols::PRE_PAIR,
            "_ZN19tf_experts3_prefill14prefill_kernelILi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i"
        );
        assert_eq!(
            symbols::PRE_DOWN,
            "_ZN19tf_experts3_prefill14prefill_kernelILi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_PvifS6_i"
        );
        assert_eq!(symbols::WIDEN, "tf_experts3_widen");
        assert_eq!(symbols::PLANES, "tf_experts3_planes");
    }
}
