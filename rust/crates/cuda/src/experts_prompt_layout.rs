//! NVFP4 prompt staging geometry: 64 regular pairs or 128 paired-chunk pairs
//! an item.
//!
//! Port of `zig/src/cuda/experts_prompt_layout.zig` (26 lines).

/// The staged shared-memory bytes for `rows` rows: as many stages as fit the
/// 48 KiB budget.
fn staged_smem(parts: usize, wn: usize, rows: usize) -> u32 {
    let stage = ((rows * 8 + wn * 2 * parts * 36) * 16) as u32;
    let stages = if stage * 4 <= 49152 {
        4
    } else if stage * 3 <= 49152 {
        3
    } else {
        2
    };
    stages * stage
}

/// The prompt staging bytes: 64 regular pairs an item.
///
/// Upstream: `experts_prompt_layout.zig:11  pub fn promptSmem`.
pub fn prompt_smem(parts: usize, wn: usize) -> u32 {
    staged_smem(parts, wn, 64)
}

/// The paired entries' WM=2 staging: 128 rows, two x two input stages.
///
/// Upstream: `experts_prompt_layout.zig:16  pub fn pairPromptSmem`.
pub fn pair_prompt_smem(parts: usize, wn: usize) -> u32 {
    staged_smem(parts, wn, 128)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors experts_prompt_layout.zig:20: nvfp4 paired prompt staging
    /// bytes.
    #[test]
    fn nvfp4_paired_prompt_staging_bytes() {
        assert_eq!(prompt_smem(1, 8), 2 * 17408);
        assert_eq!(prompt_smem(2, 4), 2 * 17408);
        assert_eq!(prompt_smem(1, 4), 3 * 12800);
        assert_eq!(pair_prompt_smem(2, 4), 2 * 25600);
        assert_eq!(pair_prompt_smem(1, 8), 2 * 25600);
    }
}
