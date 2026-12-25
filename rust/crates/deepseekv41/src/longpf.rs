//! Long prompts on the prefill, up to the 1M limit: pure host stage-batching
//! helpers of `longpf.zig`.
//!
//! Port of the host-only parts of `zig/src/families/deepseek_v41/longpf.zig`:
//! the stream top-k split and budget formulas and the lazy-scratch switch.
//! Device buffers and prefill call emission need the CUDA runner and are not
//! part of this slice.

/// stream_topk.SPLIT: keys a program scans (positions mode).
pub const SPLIT_KEYS: i64 = 16_384;
/// stream_topk.BUDGET: bytes of selection scratch a launch, not the index budget.
pub const BUDGET: i64 = 256 << 20;
/// The runtime's own role for a row block's first position.
pub const POS_ROLE: &str = "s.longpf.pos";
/// TF_DSV41_STREAM_LAZY=1: the stream top-k's scratch held only while prompts
/// that name it prefill (256 MiB at 1M).
pub const LAZY_ROLE: &str = "L.ix.stream";

/// stream_topk.splits: programs a row over `keys` positions.
///
/// Upstream: `longpf.zig:15  pub fn splits`.
#[must_use]
pub fn splits(keys: i64) -> i64 {
    (keys + SPLIT_KEYS - 1).div_euclid(SPLIT_KEYS).max(1)
}

/// stream_topk.plan: rows a launch so its scratch (rows x splits x 2 K int64)
/// fits the budget.
///
/// Upstream: `longpf.zig:20  pub fn plan`.
#[must_use]
pub fn plan(rows: i64, keys: i64, k: i64) -> i64 {
    let per = splits(keys) * 2 * k * 8;
    if per <= 0 {
        return rows.max(1);
    }
    rows.min(BUDGET.div_euclid(per)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_and_plan_cover_a_million_key_prompt_in_budgeted_launches() {
        assert_eq!(splits(0), 1);
        assert_eq!(splits(16_384), 1);
        assert_eq!(splits(16_385), 2);
        assert_eq!(splits(1 << 20), 64);
        assert_eq!(plan(2048, 1 << 20, 512), 512);
        assert_eq!(plan(512, 1 << 20, 512), 512);
        assert_eq!(plan(100, 16_384, 512), 100);
    }
}
