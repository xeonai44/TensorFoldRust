//! The routed prompt's matrix-core tile of few rows an item
//! (`matrix_item.zig`): its host geometry constants.
//!
//! Port of the host-visible constants of
//! `zig/src/hip/launches/matrix_item.zig` (87 lines); the loaded tile and its
//! launch stay with the recorded device walks.

/// The 16-row tiles a block holds, by tier: 64 rows.
///
/// Upstream: `matrix_item.zig:12  pub const row_tiles`.
pub const ROW_TILES: [usize; 1] = [4];

/// The most rows a tuning row's `few_rows` can cut at: what the tile sends to
/// its K-parallel passes (`kItemFewRows`).
///
/// Upstream: `matrix_item.zig:13  pub const few_rows`.
pub const FEW_ROWS: usize = 8;

/// The rows of a tier's block.
///
/// Upstream: `matrix_item.zig:28  pub fn rows`.
#[must_use]
pub fn rows(tier: usize) -> usize {
    16 * ROW_TILES[tier]
}
