//! Pure-host launch admission guards and geometry of the HIP launch modules:
//! the shape/row/stride checks each launcher runs before touching a stream,
//! the affine split count, the EXL3 wave/LDS helpers and the topk512 bounds.
//!
//! Host-safe port of the test-bearing pure-host slices in
//! `zig/src/hip/launches/affine.zig` (`splitCount`):547, `conv.zig`
//! (`promptPrepFits`):104, `draft.zig` (`ringPutFits`, `dynConvFits`,
//! `maskRowsFits`):87/108/131, `dsv41.zig` (`fits`):27, and `exl3.zig`
//! (`widthIndex`, `fits`, `waves`, `sharedBytes`):33-52, with their inline
//! walks. The affine `rowLanes` walk is already mirrored in `affine.rs`; the
//! loaded launchers, function resolution, argument packing and the actual
//! `hipLaunchKernelGGL` calls stay device gaps.

/// `launches/affine.zig:80 const fast_n = 256`.
pub const AFFINE_FAST_N: i32 = 256;

/// The split count of a decode launch. Upstream: `Kernels.splitCount`
/// (`launches/affine.zig:547`): 1 unless `mode` is 2 (the tests' forced
/// comparison) and the groups divide.
#[must_use]
pub fn affine_split_count(m: i32, n: i32, k: i32, group: i32, mode: i32) -> i32 {
    if mode != 2 || m < 1 || n < 512 {
        return 1;
    }
    if !(group == 32 || group == 64 || group == 128) || k < group || k % group != 0 {
        return 1;
    }
    let groups = k / group;
    if groups < 2 {
        return 1;
    }
    // A full row tile or a wide column grid already fills the card.
    let blocks = (n + AFFINE_FAST_N - 1) / AFFINE_FAST_N * ((m + 8 - 1) / 8);
    if blocks < 1 {
        return 1;
    }
    let mut want = 256 / blocks;
    if want < 2 {
        want = 2;
    }
    if want > groups {
        want = groups;
    }
    let mut count = want;
    while count >= 2 {
        if groups % count == 0 {
            return count;
        }
        count -= 1;
    }
    1
}

/// A DeltaNet layer's prompt prep admission. Upstream: `promptPrepFits`
/// (`launches/conv.zig:104`).
#[must_use]
pub fn prompt_prep_fits(kernel: i32, kwidth: i32, len: i32) -> bool {
    (1..=8).contains(&kernel) && kwidth % 128 == 0 && len >= 1
}

/// A draft ring put's admission. Upstream: `ringPutFits`
/// (`launches/draft.zig:87`).
#[must_use]
pub fn ring_put_fits(rows: usize, width: usize, pos0: u64, ring_rows: usize) -> bool {
    ring_rows >= rows && width != 0 && pos0 <= i64::MAX as u64
}

/// The dynamic conv's admission. Upstream: `dynConvFits`
/// (`launches/draft.zig:108`).
#[must_use]
pub fn dyn_conv_fits(d: usize, group: usize, branch: usize, block_rows: usize) -> bool {
    group != 0 && d % group == 0 && branch <= 1 && block_rows != 0
}

/// The mask rows' admission. Upstream: `maskRowsFits`
/// (`launches/draft.zig:131`).
#[must_use]
pub fn mask_rows_fits(d: usize, block_rows: usize) -> bool {
    block_rows >= 2 && d != 0
}

/// DeepSeek-V4.1 topk512's constants. Upstream: `launches/dsv41.zig:11`-`:12`.
pub const DSV41_KEEP: usize = 512;
pub const DSV41_BLOCK: usize = 1024;

/// DeepSeek-V4.1 topk512's admission. Upstream: `fits`
/// (`launches/dsv41.zig:27`): at least one row of at least one score, each
/// within an int.
#[must_use]
pub fn topk_fits(rows: usize, width: usize) -> bool {
    rows > 0 && width > 0 && rows <= i32::MAX as usize && width <= i32::MAX as usize
}

/// EXL3's trellis widths with a linear (half-bits a weight, 2 to 8 bits).
/// Upstream: `launches/exl3.zig:15`.
pub const EXL3_WIDTHS: [u32; 6] = [4, 6, 8, 10, 12, 16];
/// The waves a block splits K over. Upstream: `launches/exl3.zig:16`.
pub const EXL3_WAVE_COUNTS: [u32; 2] = [4, 8];

/// The index of a trellis width in `EXL3_WIDTHS`. Upstream: `widthIndex`
/// (`launches/exl3.zig:33`).
#[must_use]
pub fn exl3_width_index(halves: u32) -> Option<usize> {
    EXL3_WIDTHS.iter().position(|&w| w == halves)
}

/// Whole 128-wide blocks of K and N and at least one row, each within the
/// kernels' int arguments. Upstream: `fits` (`launches/exl3.zig:38`).
#[must_use]
pub fn exl3_fits(rows: usize, k: usize, n: usize) -> bool {
    let most = i32::MAX as usize;
    if rows == 0 || k == 0 || n == 0 || rows > most || k > most || n > most {
        return false;
    }
    k % 128 == 0 && n % 128 == 0
}

/// CUDA's dense plan without a K split: 8 waves from 64 column blocks when
/// each wave keeps 8 k tiles, else 4. Upstream: `waves`
/// (`launches/exl3.zig:45`).
#[must_use]
pub fn exl3_waves(k: usize, n: usize) -> u32 {
    if n / 128 >= 64 && k / 16 / 8 >= 8 {
        8
    } else {
        4
    }
}

/// The linear's LDS for its waves' sums: 128 floats a wave and row, at most
/// 8 rows. Upstream: `sharedBytes` (`launches/exl3.zig:50`).
#[must_use]
pub fn exl3_shared_bytes(wk: u32, rows: usize) -> u32 {
    wk * rows.min(8) as u32 * 128 * 4
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `launches/affine.zig:566` "the split count follows the C rule".
    #[test]
    fn the_split_count_follows_the_c_rule() {
        assert_eq!(1, affine_split_count(1, 4096, 4096, 64, 0));
        assert_eq!(1, affine_split_count(1, 256, 4096, 64, 2));
        assert_eq!(8, affine_split_count(1, 4096, 512, 64, 2));
    }

    /// Mirrors `launches/conv.zig:125` "the prompt prep refuses a conv width
    /// outside 1-8, a key width off 128 and zero rows".
    #[test]
    fn the_prompt_prep_refuses_bad_conv_width_key_width_and_zero_rows() {
        for taps in [1, 4, 8] {
            assert!(prompt_prep_fits(taps, 2048, 2048));
        }
        assert!(prompt_prep_fits(4, 128, 1));
        for taps in [0, 9] {
            assert!(!prompt_prep_fits(taps, 2048, 16));
        }
        for kw in [64, 2000, 2048 + 64] {
            assert!(!prompt_prep_fits(4, kw, 16));
        }
        assert!(!prompt_prep_fits(4, 2048, 0));
    }

    /// Mirrors `launches/draft.zig:196` "the ring put refuses more rows than
    /// ring slots, a zero width and a first position past i64".
    #[test]
    fn the_ring_put_refuses_rows_width_and_position() {
        let top = i64::MAX as u64;
        assert!(ring_put_fits(16, 1024, 0, 2048));
        assert!(ring_put_fits(2048, 1024, top, 2048));
        assert!(ring_put_fits(1, 1, 0, 1));
        assert!(!ring_put_fits(2049, 1024, 0, 2048));
        assert!(!ring_put_fits(2, 1, 0, 1));
        assert!(!ring_put_fits(16, 0, 0, 2048));
        assert!(!ring_put_fits(16, 1024, top + 1, 2048));
    }

    /// Mirrors `launches/draft.zig:207` "the dyn conv refuses a width off its
    /// group, a zero group, a branch past 1 and zero block rows".
    #[test]
    fn the_dyn_conv_refuses_width_group_branch_and_block_rows() {
        for branch in [0usize, 1] {
            assert!(dyn_conv_fits(512, 16, branch, 8));
        }
        assert!(dyn_conv_fits(512, 512, 0, 1));
        for d in [511usize, 513, 512 + 8] {
            assert!(!dyn_conv_fits(d, 16, 0, 8));
        }
        assert!(!dyn_conv_fits(512, 0, 0, 8));
        for branch in [2usize, 3] {
            assert!(!dyn_conv_fits(512, 16, branch, 8));
        }
        assert!(!dyn_conv_fits(512, 16, 0, 0));
    }

    /// Mirrors `launches/draft.zig:216` "the mask rows refuse a block under 2
    /// rows and a zero width".
    #[test]
    fn the_mask_rows_refuse_small_blocks_and_zero_width() {
        for block in [2usize, 8, 16] {
            assert!(mask_rows_fits(256, block));
        }
        assert!(mask_rows_fits(1, 2));
        for block in [0usize, 1] {
            assert!(!mask_rows_fits(256, block));
        }
        assert!(!mask_rows_fits(0, 8));
    }

    /// Mirrors `launches/dsv41.zig:43` "dsv41 topk512 launches: a row a
    /// block, any width whose indices an int32 holds".
    #[test]
    fn dsv41_topk512_launch_bounds() {
        assert!(topk_fits(1, 1) && topk_fits(8192, 1 << 20) && topk_fits(1, i32::MAX as usize));
        assert!(!topk_fits(0, 512) && !topk_fits(1, 0) && !topk_fits(i32::MAX as usize + 1, 512));
        assert!(!topk_fits(1, i32::MAX as usize + 1));
        assert_eq!(DSV41_KEEP, 512);
        assert_eq!(DSV41_BLOCK, 1024);
    }

    /// Mirrors `launches/exl3.zig:102` "exl3 launches: shapes in whole blocks,
    /// CUDA's wave counts, and LDS for at most 8 rows".
    #[test]
    fn exl3_launches_shapes_waves_and_lds() {
        assert!(exl3_fits(1, 5120, 129280) && exl3_fits(128, 512, 128));
        assert!(
            !exl3_fits(0, 512, 128)
                && !exl3_fits(1, 640 - 64, 128)
                && !exl3_fits(1, 512, 192)
                && !exl3_fits(1, 0, 128)
        );
        assert!(!exl3_fits(i32::MAX as usize + 1, 512, 128));
        assert_eq!(8, exl3_waves(5120, 129280));
        assert_eq!(8, exl3_waves(6144, 25600));
        assert_eq!(4, exl3_waves(512, 128));
        assert_eq!(4, exl3_waves(512, 129280));
        assert_eq!(4, exl3_waves(5120, 63 * 128));
        assert_eq!(8, exl3_waves(1024, 64 * 128));
        assert_eq!(4, exl3_waves(1024 - 128, 64 * 128));
        assert_eq!(4 * 128 * 4, exl3_shared_bytes(4, 1));
        assert_eq!(8 * 8 * 128 * 4, exl3_shared_bytes(8, 64));
        assert_eq!(Some(5), exl3_width_index(16));
        assert_eq!(None, exl3_width_index(14));
        assert_eq!(EXL3_WIDTHS, [4, 6, 8, 10, 12, 16]);
        assert_eq!(EXL3_WAVE_COUNTS, [4, 8]);
    }
}
