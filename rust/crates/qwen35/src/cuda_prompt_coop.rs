//! `TF_QWEN_PROMPT_COOP` host planning: a Qwen prompt chunk of 49 to 1,536
//! rows over an e4m3 cache, each 16-row fold shared by 2 to 4 warps.
//!
//! Port of the host-portable half of
//! `zig/src/families/qwen3_5/cuda_prompt_coop.zig` (164 lines): the block
//! `Shape` geometry, the tuned SM count and row bounds, the block-time fit
//! (`pick`/`choose`) and all three inline walks (`:132`, `:140`, `:157`).
//! The CUDA module lookup (`resolve` `:44`), switch state (`mode` `:55`,
//! `verifies` `:68`), engine admission (`admits` `:78`) and launch (`run`
//! `:113`) stay device gaps with the unported CUDA engine.

use crate::cuda_mtp_memory::MOST_VERIFY;

/// A block shape: `p` warps a chain (16 rows of one query head) and `ch`
/// chains a block (one key head, 64 rows)
/// (`cuda_prompt_coop.zig:11  pub const Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub p: u32,
    pub ch: u32,
}

impl Shape {
    /// `prefill_attention_coop.cuh`'s `Shape::SMEM`: two key slots, the
    /// staged queries, and the exchanged words
    /// (`cuda_prompt_coop.zig:16  pub fn shared`).
    #[must_use]
    pub fn shared(self) -> u32 {
        (2 * 32 * 32 + self.ch * 16 * 32) * 16
            + (self.ch * 8 * 2 * 32 + self.ch * 8 * 16 + self.ch * self.p * 16) * 4
    }

    /// Blocks a 64-row block and key head: its 24 chains over `ch`
    /// (`cuda_prompt_coop.zig:22  fn perBlock`).
    #[must_use]
    pub fn per_block(self) -> u32 {
        24 / self.ch
    }
}

/// The four screened block shapes (`cuda_prompt_coop.zig:26  pub const shapes`).
pub const SHAPES: [Shape; 4] = [
    Shape { p: 4, ch: 2 },
    Shape { p: 4, ch: 3 },
    Shape { p: 2, ch: 4 },
    Shape { p: 2, ch: 6 },
];

/// Each shape's block time against the tile kernel's block (8 chains in 8
/// warps), one block of either on every SM
/// (`cuda_prompt_coop.zig:28  const block_time`).
const BLOCK_TIME: [f32; 4] = [0.335, 0.422, 0.52, 0.71];
/// The SM count the block times are fitted on; a card of another count keeps
/// the other prompt kernels (`cuda_prompt_coop.zig:30  pub const tuned_sms`).
pub const TUNED_SMS: usize = 170;
/// Chunks of up to `fewest_rows` - 1 rows keep the other prompt kernels
/// (`cuda_prompt_coop.zig:32  pub const fewest_rows`).
pub const FEWEST_ROWS: usize = 49;
/// The largest chunk this path takes (`cuda_prompt_coop.zig:33  pub const most_rows`).
pub const MOST_ROWS: usize = 1536;
/// Query heads a key head the kernel is built for, the 27B's 24 over 4
/// (`cuda_prompt_coop.zig:35  const group`).
const GROUP: usize = 6;

// The tile kernel's rows are compared out of e.po, the decode partials, which
// hold every chunk this path takes (`cuda_prompt_coop.zig:73-75  comptime`).
const _: () = assert!(MOST_ROWS * 2 <= MOST_VERIFY * 64 * 4);
// 47 and 48 rows keep the split passes' rows (`cuda_prompt_coop.zig:141`).
const _: () = assert!(FEWEST_ROWS - 1 <= crate::cuda_prompt_split::MOST_ROWS);

/// The rule: a chunk's shape from its rows, the cached keys, the card's SMs,
/// the heads and the cache type, else `None`
/// (`cuda_prompt_coop.zig:85  pub fn pick`).
#[must_use]
pub fn pick(
    rows: usize,
    cached: usize,
    sms: usize,
    kv_heads: usize,
    q_heads: usize,
    fp8: bool,
) -> Option<usize> {
    let _ = cached; // a shape's block and the tile kernel's scan the same keys
    if sms != TUNED_SMS || !fp8 || kv_heads == 0 || q_heads != GROUP * kv_heads {
        return None;
    }
    if !(FEWEST_ROWS..=MOST_ROWS).contains(&rows) {
        return None;
    }
    choose(rows, sms, kv_heads)
}

/// The shape for a chunk: the fewest predicted waves times block time; `None`
/// when the tile kernel is as quick
/// (`cuda_prompt_coop.zig:93  pub fn choose`).
///
/// Labelled adaptation: zero rows or zero SMs returns `None` instead of
/// trapping on the underflow/zero divisor; every admitted chunk is identical.
#[must_use]
pub fn choose(rows: usize, sms: usize, kv_heads: usize) -> Option<usize> {
    if rows == 0 || sms == 0 {
        return None;
    }
    let blocks = rows.div_ceil(64);
    let last_groups = rows.div_ceil(16) - 4 * (blocks - 1); // 16-row groups of the last 64-row block
    // the tile kernel's blocks: 3 of 8 chains (2 query heads x 64 rows) for
    // every key head and 64-row block
    let tile_waves = (blocks * kv_heads * 3).div_ceil(sms);
    let mut best: Option<usize> = None;
    let mut best_t: f32 = 0.97 * (tile_waves as f32);
    for (i, (&c, &cost)) in SHAPES.iter().zip(BLOCK_TIME.iter()).enumerate() {
        let last = (last_groups * GROUP).div_ceil(c.ch as usize); // blocks of the last 64-row block that hold a row
        let active = ((blocks - 1) * c.per_block() as usize + last) * kv_heads;
        let t = (active.div_ceil(sms) as f32) * cost;
        if t < best_t {
            best_t = t;
            best = Some(i);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prompt_coop.zig:132` test "Qwen prompt coop: the block
    /// shape per chunk size on 170 SMs and four key heads".
    #[test]
    fn coop_block_shape_per_chunk_size_on_170_sms_and_four_key_heads() {
        // null: the tile kernel already fills one or two waves
        for (rows, want) in [
            (49usize, Some(0usize)),
            (100, Some(0)),
            (224, Some(0)),
            (256, Some(1)),
            (320, Some(1)),
            (352, Some(2)),
            (448, Some(2)),
            (480, Some(3)),
            (640, Some(3)),
            (960, Some(1)),
            (1024, Some(3)),
            (1344, Some(3)),
        ] {
            assert_eq!(choose(rows, 170, 4), want, "rows {rows}");
        }
        for rows in [704usize, 896, 1408, 1536] {
            assert_eq!(choose(rows, 170, 4), None, "rows {rows}");
        }
    }

    /// Mirrors `cuda_prompt_coop.zig:140` test "Qwen prompt coop: 47 and 48
    /// rows keep the split passes' rows, 49 rows take a shape, at any cache
    /// length".
    #[test]
    fn coop_47_and_48_rows_keep_split_and_49_rows_take_a_shape() {
        for cached in [0usize, 4096, 32768, 140000, 262095] {
            for rows in [1usize, 16, 47, 48] {
                assert_eq!(pick(rows, cached, 170, 4, 24, true), None);
            }
            assert_eq!(pick(49, cached, 170, 4, 24, true), Some(0));
            assert_eq!(pick(1344, cached, 170, 4, 24, true), Some(3));
            assert_eq!(pick(1537, cached, 170, 4, 24, true), None);
            // a bf16 cache and other head layouts keep the tile kernel
            assert_eq!(pick(49, cached, 170, 4, 24, false), None);
            assert_eq!(pick(49, cached, 170, 4, 16, true), None);
            assert_eq!(pick(49, cached, 170, 0, 0, true), None);
            // a card of another SM count than the block times' own keeps them too
            for sms in [0usize, 48, 82, 84, 188] {
                assert_eq!(pick(49, cached, sms, 4, 24, true), None);
            }
        }
    }

    /// Mirrors `cuda_prompt_coop.zig:157` test "Qwen prompt coop: the shared
    /// memory each shape asks for stays within one block's 99 KiB".
    #[test]
    fn coop_shared_memory_stays_within_99_kib() {
        for (c, bytes) in SHAPES.iter().zip([54784u32, 65792, 76288, 98048]) {
            assert_eq!(c.shared(), bytes);
            assert!(c.shared() <= 99 * 1024);
            assert_eq!(c.per_block() * c.ch, 24);
        }
    }

    /// Port-added: the tuned bounds and safe zero-row/zero-SM handling keep
    /// the fit finite and leave non-tuned geometry alone.
    #[test]
    fn coop_constants_and_zero_guards() {
        assert_eq!(TUNED_SMS, 170);
        assert_eq!(FEWEST_ROWS, 49);
        assert_eq!(MOST_ROWS, 1536);
        assert_eq!(choose(0, 170, 4), None);
        assert_eq!(choose(49, 0, 4), None);
        assert_eq!(pick(0, 0, 170, 4, 24, true), None);
        assert_eq!(pick(1536, 0, 170, 4, 24, true), choose(1536, 170, 4));
        for c in SHAPES {
            assert!(c.p > 0 && c.ch > 0 && 24 % c.ch == 0);
        }
    }
}
