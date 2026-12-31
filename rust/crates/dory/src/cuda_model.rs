//! Host geometry of Dory's CUDA model: the sliding ring size and the bytes
//! one stream's caches take at a context.
//!
//! Port of the host portions of `zig/src/families/dory/cuda_model.zig`
//! (constants `:16`-`:25`, `ringSize` `:28`-`:30`, `streamBytes` `:100`-
//! `:102`, and the inline ring test). Device buffers, launches, weights and
//! the CUDA model stay unported.

use crate::config::Config;
use crate::memory;

/// Upstream: `cuda_model.zig:16  pub const eps`.
pub const EPS: f32 = 1e-6;
/// Prompt rows a forward takes at most: one stream's chunk.
/// Upstream: `cuda_model.zig:18  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 2048;
/// Decode rows a forward takes over every stream's window.
/// Upstream: `cuda_model.zig:20  pub const round_rows`.
pub const ROUND_ROWS: usize = 128;
/// The widest verify window of one stream.
/// Upstream: `cuda_model.zig:22  pub const window_rows`.
pub const WINDOW_ROWS: usize = 16;
/// Decode rows an attention call takes.
/// Upstream: `cuda_model.zig:24  const attend_rows`.
pub const ATTEND_ROWS: usize = 16;
/// Key-block granularity of a sliding ring.
/// Upstream: `cuda_model.zig:25  const key_block`.
pub const KEY_BLOCK: usize = 64;

/// Keys a sliding cache keeps: a chunk's rows written before its first row
/// reads back its window.
///
/// Upstream: `cuda_model.zig:28  pub fn ringSize`.
/// Labelled adaptation: `div_ceil` is the same ceiling over `rows + window`
/// when `KEY_BLOCK` is a power of two.
#[must_use]
pub fn ring_size(rows: usize, window: usize) -> usize {
    (rows + window).div_ceil(KEY_BLOCK) * KEY_BLOCK
}

/// Bytes one stream's caches take at `context` positions (the loop count is
/// the config's).
///
/// Upstream: `cuda_model.zig:100  pub fn streamBytes`.
#[must_use]
pub fn stream_bytes(c: &Config, context: usize) -> usize {
    memory::stream_bytes(c, context, ring_size(PROMPT_ROWS, c.window))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_model.zig` test "a sliding ring holds a prompt chunk and
    /// its window in whole key blocks".
    #[test]
    fn a_sliding_ring_holds_a_prompt_chunk_and_its_window_in_whole_key_blocks() {
        assert_eq!(3072, ring_size(PROMPT_ROWS, 1024));
        assert_eq!(1088, ring_size(WINDOW_ROWS, 1024));
    }
}
