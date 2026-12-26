//! Host layout and decode-call plan of LFM2-MoE's shared segment dispatch: the
//! per-layer stream table entry, its byte size, the shared-round choice and the
//! tiles/sub-span arithmetic.
//!
//! Port of the host half of `zig/src/families/lfm2_moe/segments.zig` (`Seg`,
//! `table_bytes`, `Plan`, `batched`, and the table/row-map/tile arithmetic of
//! `prepare`). Metal `Scratch`/`Cache` buffers, residency declarations and the
//! `lfm2_seg` kernel dispatch need a device and are not part of this slice.

use crate::state;

/// `lfm2_segments.metal`'s `lfm2_seg`: a stream's cache at one layer, its rows
/// from `base`, key count and sub-spans.
///
/// Upstream: `segments.zig:7  pub const Seg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub keys: u64,
    pub values: u64,
    pub conv: u64,
    pub base: u32,
    pub rows: u32,
    pub len: u32,
    pub cap: u32,
    pub subs: u32,
    pub pad: u32,
}

/// Bytes of one layer's table in `Scratch.segs`.
///
/// Upstream: `segments.zig:10  pub const table_bytes`.
pub const TABLE_BYTES: usize = state::BATCH_ROWS * std::mem::size_of::<Seg>();

/// The attention's 8-row tiles over every stream and the grid depth (chunks
/// times sub-spans) the deepest needs.
///
/// Upstream: `segments.zig:13  pub const Plan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub tiles: u32,
    pub used: u32,
}

/// Whether a call takes these kernels: a recorded window of more than one
/// stream.
///
/// Upstream: `segments.zig:16  pub fn batched`.
#[must_use]
pub fn batched(record: bool, streams: usize) -> bool {
    record && streams > 1
}

/// One stream's cache shape in a shared round: rows and cache length/capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    pub rows: usize,
    pub len: usize,
    pub capacity: usize,
}

/// One stream's entry in a layer's shared-round table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableEntry {
    pub base: u32,
    pub rows: u32,
    pub len: u32,
    pub cap: u32,
    pub subs: u32,
}

/// The host plan `prepare` derives from the streams: tiles, deepest sub-span
/// grid, the row map (stream index per row) and the table's per-stream entries
/// (`base`, `rows`, `len`, `cap`, `subs`), in stream order.
///
/// Upstream: `segments.zig:25  pub fn prepare`.
///
/// # Errors
/// None; an over-wide batch is truncated to the scratch's row bound by the caller.
#[must_use]
pub fn prepare_plan(streams: &[StreamShape]) -> (Plan, Vec<u32>, Vec<TableEntry>) {
    let mut plan = Plan::default();
    let mut rowseg = Vec::new();
    let mut table = Vec::new();
    let mut base = 0usize;
    for (j, seg) in streams.iter().enumerate() {
        // A stream of more than split_rows rows folds a chunk's sub-spans in
        // its tiles, as its own call would.
        let subs: u32 = if seg.rows > state::SPLIT_ROWS {
            1
        } else {
            state::SUBS as u32
        };
        for _ in 0..seg.rows.div_ceil(8) {
            plan.tiles += 1;
        }
        let used: u32 =
            (seg.len + seg.rows).div_ceil(state::CHUNK_KEYS) as u32 * subs;
        plan.used = plan.used.max(used);
        rowseg.extend(std::iter::repeat_n(j as u32, seg.rows));
        table.push(TableEntry {
            base: base as u32,
            rows: seg.rows as u32,
            len: seg.len as u32,
            cap: seg.capacity as u32,
            subs,
        });
        base += seg.rows;
    }
    (plan, rowseg, table)
}

/// Whether `streams` fits one shared round's per-layer table (`batch_rows`
/// stream columns).
#[must_use]
pub fn table_holds(streams: usize) -> bool {
    streams <= state::BATCH_ROWS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `segments.zig:68  test "lfm2_moe: a shared round's table reaches only cache buffers it declares, and maps its rows and tiles"`.
    /// Adaptation: the Metal `Scratch`/`Cache` buffers and residency
    /// declarations are a gap; the host table layout, row map and tile plan
    /// arithmetic are checked here.
    #[test]
    fn lfm2_moe_a_shared_rounds_table_reaches_only_cache_buffers_it_declares_and_maps_its_rows_and_tiles()
    {
        assert_eq!(std::mem::size_of::<Seg>(), 48);
        assert_eq!(TABLE_BYTES, 32 * 48);
        assert!(batched(true, 2));
        assert!(!batched(true, 1));
        assert!(!batched(false, 4));
        assert!(table_holds(2));
        let streams = [
            StreamShape {
                rows: 9,
                len: 5,
                capacity: 64,
            },
            StreamShape {
                rows: 1,
                len: 40,
                capacity: 64,
            },
        ];
        let (plan, rowseg, table) = prepare_plan(&streams);
        assert_eq!(plan.tiles, 3);
        assert_eq!(plan.used, state::SUBS as u32);
        assert_eq!(rowseg[..10], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        // each layer's table entry carries base/rows/len/cap/subs
        assert_eq!(
            table[0],
            TableEntry {
                base: 0,
                rows: 9,
                len: 5,
                cap: 64,
                subs: 1
            }
        );
        assert_eq!(
            table[1],
            TableEntry {
                base: 9,
                rows: 1,
                len: 40,
                cap: 64,
                subs: state::SUBS as u32
            }
        );
    }
}
