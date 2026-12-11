//! Pure dispatch policy and scratch geometry for Metal's reusable
//! relative-bias table.
//!
//! Port of `zig/src/families/inkling2/metal/relbias_plan.zig` (45 lines).

/// The distance extent of the table.
pub const EXTENT: usize = 1024;
/// The query heads the table serves.
pub const HEADS: u32 = 24;
/// The key/value heads.
pub const KV_HEADS: u32 = 8;
/// The shortest context at which the table is active.
pub const DEFAULT_MIN_CONTEXT: u32 = 15 * 16384 + 1;

/// The attention shape the table covers.
///
/// Upstream: `relbias_plan.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Scalar,
    Gqa,
    Other,
}

/// The kernel's head arguments.
///
/// Upstream: `relbias_plan.zig:9  pub const Args`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Args {
    pub heads: u32,
    pub kv_heads: u32,
}

/// Whether the reusable table applies to this attention.
///
/// Upstream: `relbias_plan.zig:11  pub fn enabled`.
#[allow(clippy::too_many_arguments)] // mirrors upstream's eight facts
pub fn enabled(
    min_context: u32,
    context: usize,
    query_heads: u32,
    key_value_heads: u32,
    window: u32,
    segments: usize,
    tree: bool,
    kind: Kind,
) -> bool {
    query_heads == HEADS
        && key_value_heads == KV_HEADS
        && min_context > 0
        && context >= min_context as usize
        && window == 0
        && segments == 1
        && !tree
        && kind != Kind::Other
}

/// The scratch bytes for `rows`.
///
/// Upstream: `relbias_plan.zig:26  pub fn scratchBytes`.
pub fn scratch_bytes(rows: usize) -> usize {
    rows * HEADS as usize * EXTENT * 2
}

/// The table offset of one row's head and distance.
///
/// Upstream: `relbias_plan.zig:30  pub fn offset`.
pub fn offset(row: usize, head: usize, distance: usize) -> usize {
    debug_assert!(head < HEADS as usize && distance < EXTENT);
    (row * HEADS as usize + head) * EXTENT + distance
}

/// The kernel's grid: one warp projects three query heads over a 32-key
/// distance tile.
///
/// Upstream: `relbias_plan.zig:36  pub fn grid`.
///
/// # Errors
/// [`Inkling2RelBiasHeads`] for no rows.
pub fn grid(rows: usize) -> Result<[u32; 3], Inkling2RelBiasHeads> {
    if rows == 0 {
        return Err(Inkling2RelBiasHeads);
    }
    Ok([(rows * KV_HEADS as usize) as u32, (EXTENT / 32) as u32, 1])
}

/// The grid's refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inkling2RelBiasHeads;

impl std::fmt::Display for Inkling2RelBiasHeads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Inkling2RelBiasHeads")
    }
}

impl std::error::Error for Inkling2RelBiasHeads {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors relbias_plan.zig:41: the table gate follows sixteen active
    /// global chunks.
    #[test]
    fn the_table_gate_follows_sixteen_active_global_chunks() {
        assert_eq!(DEFAULT_MIN_CONTEXT, 245761);
        assert!(!enabled(
            DEFAULT_MIN_CONTEXT,
            245760,
            HEADS,
            KV_HEADS,
            0,
            1,
            false,
            Kind::Gqa
        ));
        assert!(enabled(
            DEFAULT_MIN_CONTEXT,
            245761,
            HEADS,
            KV_HEADS,
            0,
            1,
            false,
            Kind::Gqa
        ));
    }

    /// Upstream has no walk for the geometry; this one pins the scratch, the
    /// offset and the grid.
    #[test]
    fn the_scratch_offset_and_grid_are_the_tables() {
        assert_eq!(scratch_bytes(2), 2 * 24 * 1024 * 2);
        assert_eq!(offset(0, 0, 0), 0);
        assert_eq!(offset(1, 0, 0), 24 * 1024);
        assert_eq!(offset(0, 1, 0), 1024);
        assert_eq!(offset(0, 0, 1), 1);
        assert_eq!(grid(2), Ok([16, 32, 1]));
        assert_eq!(grid(0), Err(Inkling2RelBiasHeads));
    }
}
