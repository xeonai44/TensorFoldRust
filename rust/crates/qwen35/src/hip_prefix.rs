//! The chunks a prompt pass runs in, and the gap between the snapshots it
//! keeps.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/engine/prefix.zig` (41
//! lines) and its two tests, plus the `hip_serve` prefix constants it reads
//! (`zig/src/hip_serve/prefix.zig:12,15`).

/// A snapshot this close to the prompt's end saves too little to keep next to
/// the one before it.
///
/// Upstream: `engine/prefix.zig:7  pub const min_gap`.
pub const MIN_GAP: usize = 256;

/// Cuts sit on page edges, multiples of the recurrence's chunk, so a resumed
/// span chunks as a fresh prompt does.
///
/// Upstream: `engine/prefix.zig:10  pub const step`.
pub const STEP: usize = 64;

/// Rows a prompt pass advances between two rounds when no other stream
/// decodes; steps end on multiples of it.
///
/// Upstream: `engine/prefix.zig:13  pub const chunk`.
pub const CHUNK: usize = 1024;

/// Rows from which a prompt pass synchronizes and asks its cancel after every
/// layer (fewer: it runs through).
///
/// Upstream: `hip_serve/prefix.zig:12  pub const poll_rows`.
pub const POLL_ROWS: usize = 512;

/// Single ranks poll layer edges from poll_rows; TP ranks stop together
/// between chunks.
///
/// Upstream: `hip_serve/prefix.zig:15  pub fn pollsLayers`.
#[must_use]
pub fn polls_layers(world: usize, rows: usize) -> bool {
    world == 1 && rows >= POLL_ROWS
}

/// Where the step from `at` ends: the next multiple of `rows`, or `limit`
/// when that comes first.
///
/// Upstream: `engine/prefix.zig:22  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(at: usize, limit: usize, rows: usize) -> usize {
    limit.min((at / rows + 1) * rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `engine/prefix.zig:26  test "a prompt step ends on the next multiple of its rows, or the prompt's cut"`.
    #[test]
    fn prompt_step_ends_on_next_multiple_or_cut() {
        assert_eq!(chunk_end(0, 5000, CHUNK), 1024);
        assert_eq!(chunk_end(0, 5000, 512), 512);
        assert_eq!(chunk_end(512, 5000, 512), 1024);
        assert_eq!(chunk_end(700, 5000, CHUNK), 1024);
        assert_eq!(chunk_end(700, 900, 512), 900);
    }

    /// Mirrors `engine/prefix.zig:34  test "every prompt chunk a server pass runs stops at a layer edge when cancelled"`.
    #[test]
    fn long_single_rank_chunks_poll_layers() {
        // a 1024-row chunk of a 27B on gfx1151 takes about 5 s: the cancel must not wait for all of it
        assert!(polls_layers(1, CHUNK));
        assert!(polls_layers(1, 512)); // the policy's default fill_rows, while other streams decode
        assert!(polls_layers(1, 2048));
        assert!(!polls_layers(1, 20)); // a short prompt runs through: a sync a layer would only slow it
        assert!(!polls_layers(2, CHUNK)); // tensor parallelism: the ranks stop together, between chunks
    }
}
