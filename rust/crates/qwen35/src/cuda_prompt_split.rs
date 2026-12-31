//! `TF_QWEN_PROMPT_SPLITK` host planning: a Qwen prompt chunk of at most
//! 64 rows over an e4m3 cache, its keys spread over every SM.
//!
//! Port of the host-portable half of
//! `zig/src/families/qwen3_5/cuda_prompt_split.zig` (187 lines): the kernel
//! symbols and shared-memory geometry, the key-tile/segment/scratch
//! arithmetic and its inline walk at `:171`. The CUDA module lookup
//! (`resolve` `:34`), switch state (`mode` `:50`, `verifies` `:63`), engine
//! admission (`admits` `:78`), argument packing (`cacheWords` `:89`,
//! `geoArgs` `:98`) and launches (`run` `:119`, `same` `:156`) stay device
//! gaps with the unported CUDA engine.

/// The tile kernel's one row block: the passes run once a group of 16 rows
/// (`cuda_prompt_split.zig:22  pub const most_rows`).
pub const MOST_ROWS: usize = 64;
/// Query heads a key head the kernels are built for, the 27B's 24 over 4
/// (`cuda_prompt_split.zig:24  pub const group`).
pub const GROUP: usize = 6;
/// Warps a block (`cuda_prompt_split.zig:25  pub const threads`).
pub const THREADS: usize = 32 * GROUP;
/// Two 32-key slots and six warps' staged queries of 256 dims (A_SMEM)
/// (`cuda_prompt_split.zig:27  pub const scores_shared`).
pub const SCORES_SHARED: u32 = ((2 * 32 * 32 + GROUP * 16 * 32) * 16) as u32;
/// 8-dim output fragments a chain warp (CW) and its four value tiles in
/// flight (C_SMEM) (`cuda_prompt_split.zig:29  pub const chain_fragments`).
pub const CHAIN_FRAGMENTS: usize = 2;
/// C_SMEM's bytes (`cuda_prompt_split.zig:30  pub const chain_shared`).
pub const CHAIN_SHARED: u32 = (4 * 64 * CHAIN_FRAGMENTS * 16) as u32;
/// Key segments a key head for the score passes at most
/// (`cuda_prompt_split.zig:32  pub const most_segments`).
pub const MOST_SEGMENTS: usize = 88;

/// `geo_sig` (`cuda_prompt_split.zig:12`).
const GEO_SIG: &str = "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii";

/// The mangled kernel symbols (`cuda_prompt_split.zig:13  pub const symbols`);
/// index 0 a whole window, 1 pages (upstream doc comment at `:10`).
pub mod symbols {
    use super::GEO_SIG;

    /// `symbols.maxima` (`cuda_prompt_split.zig:14`).
    pub const MAXIMA: [&str; 2] = [
        concat!(
            "_ZN16tf_prefill_split13scores_kernelILi0ELb0EEEv",
            "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii",
            "iiPfS7_PjSA_"
        ),
        concat!(
            "_ZN16tf_prefill_split13scores_kernelILi0ELb1EEEv",
            "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii",
            "iiPfS7_PjSA_"
        ),
    ];
    /// `symbols.weights` (`cuda_prompt_split.zig:15`).
    pub const WEIGHTS: [&str; 2] = [
        concat!(
            "_ZN16tf_prefill_split13scores_kernelILi1ELb0EEEv",
            "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii",
            "iiPfS7_PjSA_"
        ),
        concat!(
            "_ZN16tf_prefill_split13scores_kernelILi1ELb1EEEv",
            "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii",
            "iiPfS7_PjSA_"
        ),
    ];
    /// `symbols.chain` (`cuda_prompt_split.zig:16`).
    pub const CHAIN: [&str; 2] = [
        concat!(
            "_ZN16tf_prefill_split12chain_kernelILb0EEEv",
            "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii",
            "iPKjS7_S7_PS1_"
        ),
        concat!(
            "_ZN16tf_prefill_split12chain_kernelILb1EEEv",
            "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii",
            "iPKjS7_S7_PS1_"
        ),
    ];
    /// `symbols.scan` (`cuda_prompt_split.zig:17`).
    pub const SCAN: &str = "_ZN16tf_prefill_split11scan_kernelEPKfPfS2_iii";
    /// `symbols.diff` (`cuda_prompt_split.zig:18`).
    pub const DIFF: &str = "_ZN16tf_prefill_split11diff_kernelEPKtS1_iPj";

    // `GEO_SIG` is concatenated into the constants above literally; keep the
    // upstream spelling visible for byte-for-byte comparison.
    const _: () = assert!("PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii".len() == GEO_SIG.len());
}

/// Key tiles the tile kernel's block folds: those of its last row
/// (`cuda_prompt_split.zig:68  pub fn tilesOf`).
#[must_use]
pub fn tiles_of(len: usize, rows: usize) -> usize {
    (len + rows - 1) / 64 + 1
}

/// Bytes of weights (`e.po`) and of maxima, factors and sums (`e.logits`) a
/// chunk's tiles take (`cuda_prompt_split.zig:73  pub fn scratchBytes`).
#[must_use]
pub fn scratch_bytes(q_heads: usize, tiles: usize) -> [usize; 2] {
    [q_heads * tiles * 2048, 3 * q_heads * tiles * 16 * 4]
}

/// Segments a key head and tiles a segment for `tiles` key tiles
/// (`cuda_prompt_split.zig:113  pub fn segments`).
///
/// Labelled adaptation: zero tiles returns `[0, 0]` instead of trapping on
/// the zero divisor; every positive tile count is upstream's arithmetic.
#[must_use]
pub fn segments(tiles: usize) -> [usize; 2] {
    let most = tiles.min(MOST_SEGMENTS);
    if most == 0 {
        return [0, 0];
    }
    let tps = tiles.div_ceil(most);
    [tiles.div_ceil(tps), tps]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_mtp_memory::MOST_VERIFY;
    use crate::cuda_sm110::HEAD_DIM;

    /// Mirrors `cuda_prompt_split.zig:171` test "split prompt attention:
    /// tiles, segments and scratch stay inside the decode partials".
    #[test]
    fn split_prompt_attention_tiles_segments_and_scratch_stay_inside_decode_partials() {
        assert_eq!(tiles_of(0, 1), 1);
        assert_eq!(tiles_of(1, 64), 2);
        assert_eq!(tiles_of(262080, 64), 4096);
        assert_eq!(segments(1), [1, 1]);
        assert_eq!(segments(88), [88, 1]);
        assert_eq!(segments(89), [45, 2]);
        for tiles in [1usize, 87, 88, 89, 2188, 4097] {
            let s = segments(tiles);
            assert!(s[0] <= MOST_SEGMENTS);
            assert!(s[0] * s[1] >= tiles);
            assert!((s[0] - 1) * s[1] < tiles);
        }
        // the decode partials hold 4,096 tiles of weights: a chunk ending at
        // position 262,143 fits, the next does not
        let partials = MOST_VERIFY * 24 * 64 * HEAD_DIM * 4;
        assert!(scratch_bytes(24, 4096)[0] <= partials);
        assert!(scratch_bytes(24, 4097)[0] > partials);
        assert_eq!(scratch_bytes(24, 4096)[1], 3 * 24 * 4096 * 64);
    }

    /// Port-added: the shared-memory and symbol constants match the kernel
    /// geometry the walk's 4,096-tile bound relies on.
    #[test]
    fn split_prompt_constants_and_symbols_are_pinned() {
        assert_eq!(MOST_ROWS, 64);
        assert_eq!(GROUP, 6);
        assert_eq!(THREADS, 192);
        assert_eq!(SCORES_SHARED, 81_920);
        assert_eq!(CHAIN_FRAGMENTS, 2);
        assert_eq!(CHAIN_SHARED, 8_192);
        assert_eq!(MOST_SEGMENTS, 88);
        assert_eq!(segments(0), [0, 0]);
        assert_eq!(symbols::MAXIMA[0].len(), 103);
        assert_eq!(symbols::WEIGHTS[1].len(), 103);
        assert_eq!(symbols::CHAIN[0].len(), 100);
        assert_eq!(
            symbols::SCAN,
            "_ZN16tf_prefill_split11scan_kernelEPKfPfS2_iii"
        );
        assert_eq!(
            symbols::DIFF,
            "_ZN16tf_prefill_split11diff_kernelEPKtS1_iPj"
        );
    }
}
