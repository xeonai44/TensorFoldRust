//! One rank's decode attention launches: main's attn_decode and attn_merge,
//! or XPU_ATTN_PREF's prefix composition.
//!
//! Port of `zig/src/xpu/attn_round.zig` (66 lines). The launch body needs
//! the XPU runtime's kernel table and is left unported; the pure round maths
//! and its port-added test are present.

/// decode.cl's PREMIN: XPU_ATTN_PREF leaves rows below it on the slices.
///
/// Upstream: `attn_round.zig:7  pub const PREMIN`.
pub const PREMIN: u32 = 1024;
/// Upstream: `qwen27.zig:65  pub const SPLIT`.
pub const SPLIT: u32 = 32;
/// Upstream: `attn_round.zig:9  const scale`.
pub const SCALE: f32 = 1.0 / 16.0;
/// Upstream: `qwen27.zig:64  pub var MAX_CTX`.
pub const MAX_CTX: u32 = 4096;
/// Upstream: `qwen27.zig:86  pub var attn_pref`.
pub const ATTN_PREF: u32 = 0;

/// A round's rows and positions, its tree or chain tables, and the
/// multi-stream bounds. The device pointer/table handles are opaque GPU
/// state upstream carries and are omitted from this safe host shape.
///
/// Upstream: `attn_round.zig:12  pub const Round`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Round {
    pub t: u32,
    pub p0: u32,
    /// attn_decode's slices over the round's context.
    pub ns: u32,
    pub multi_max_pos: Option<u32>,
    pub tree_mode: bool,
}

/// The chunk size a round uses: XPU_ATTN_PREF, except on multi-stream tree
/// rounds (0: main's pair).
///
/// Upstream: `attn_round.zig:25  pub fn chunkSize`.
pub fn chunk_size(r: &Round) -> u32 {
    if r.multi_max_pos.is_none() || !r.tree_mode {
        ATTN_PREF
    } else {
        0
    }
}

/// Prefix chunks a round launches when its rows reach `last`; 0 keeps main's
/// attn_decode and attn_merge.
///
/// Upstream: `attn_round.zig:30  pub fn chunks`.
pub fn chunks(pre: u32, last: u32) -> u32 {
    if pre != 0 && last >= PREMIN + 16 {
        (last - 16) / pre
    } else {
        0
    }
}

/// The highest position a row of the round reads: no row is past it.
///
/// Upstream: `attn_round.zig:35  pub fn topOf`.
pub fn top_of(r: &Round) -> u32 {
    r.multi_max_pos.unwrap_or(r.p0 + 15)
}

/// A row's slices past its prefix, at chunk size `pre`.
///
/// Upstream: `attn_round.zig:40  pub fn tailSlices`.
pub fn tail_slices(pre: u32) -> u32 {
    (pre.max(PREMIN) + 16).div_ceil(SPLIT)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the round's chunk selection, prefix threshold, top
    /// position and tail-slice geometry follow upstream's formulas.
    #[test]
    fn the_rounds_chunk_selection_threshold_top_and_tail_slices_follow_the_formulas() {
        let chain = Round {
            t: 1,
            p0: 100,
            ns: 4,
            multi_max_pos: None,
            tree_mode: false,
        };
        assert_eq!(chunk_size(&chain), 0);
        assert_eq!(top_of(&chain), 115);
        let multi_chain = Round {
            multi_max_pos: Some(2047),
            ..chain
        };
        assert_eq!(chunk_size(&multi_chain), ATTN_PREF);
        assert_eq!(top_of(&multi_chain), 2047);
        let multi_tree = Round {
            tree_mode: true,
            ..multi_chain
        };
        assert_eq!(chunk_size(&multi_tree), 0);

        assert_eq!(chunks(0, 5000), 0);
        assert_eq!(chunks(128, PREMIN + 15), 0);
        assert_eq!(chunks(128, PREMIN + 16), (PREMIN + 16 - 16) / 128);
        assert_eq!(tail_slices(64), (PREMIN + 16).div_ceil(SPLIT));
        assert_eq!(tail_slices(4096), (4096u32 + 16).div_ceil(SPLIT));
    }
}
