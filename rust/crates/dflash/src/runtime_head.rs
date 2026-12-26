//! Whole-tile draft vocabulary spans preserve the borrowed target head's
//! arithmetic and map columns back to token IDs.
//!
//! Port of `zig/src/families/dflash/runtime_head.zig` (119 lines). The pure
//! host span constants and token-id mapping are ported; `Head` (Metal buffer
//! repacking, allocation and `makeIds` device upload) is the GPU runtime
//! boundary and stays a documented gap.

/// The two stock vocabulary spans of the draft head, rows [start, end)
/// (upstream `runtime_head.zig:5  pub const spans`).
pub const SPANS: [[u32; 2]; 2] = [[0, 98304], [248032, 248320]];

/// The repacked head's width: both spans without the gap
/// (upstream `runtime_head.zig:6  pub const width`).
pub const WIDTH: u32 = 98592;

/// The vocabulary column map `makeIds` fills
/// (upstream `runtime_head.zig:90  fn makeIds`): every span's token ids in
/// order, excluding the gap between them.
#[must_use]
pub fn column_ids() -> Vec<u32> {
    let mut ids = Vec::with_capacity(WIDTH as usize);
    for span in SPANS {
        for id in span[0]..span[1] {
            ids.push(id);
        }
    }
    ids
}

/// The token id for a repacked head column, if the column is inside the map
/// (upstream `runtime_head.zig:90  fn makeIds` destination indexing).
#[must_use]
pub fn id_at(column: u32) -> Option<u32> {
    if column >= WIDTH {
        return None;
    }
    let first = SPANS[0][1] - SPANS[0][0];
    if column < first {
        Some(SPANS[0][0] + column)
    } else {
        Some(SPANS[1][0] + (column - first))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `runtime_head.zig:112  test "draft vocabulary includes both stock spans and excludes their gap"`.
    #[test]
    fn draft_vocabulary_includes_both_stock_spans_and_excludes_their_gap() {
        assert_eq!(
            WIDTH,
            SPANS[0][1] - SPANS[0][0] + SPANS[1][1] - SPANS[1][0]
        );
        for span in SPANS {
            assert!(span[0] < span[1]);
            assert_eq!(0, span[0] % 32);
            assert_eq!(0, span[1] % 32);
        }
    }

    /// Port-added: the column map walks both spans in order and leaves the
    /// 149728-token gap out.
    #[test]
    fn the_column_map_walks_both_spans_without_the_gap() {
        let ids = column_ids();
        assert_eq!(ids.len(), WIDTH as usize);
        assert_eq!(ids[0], 0);
        assert_eq!(ids[98303], 98303);
        assert_eq!(ids[98304], 248032);
        assert_eq!(*ids.last().unwrap(), 248319);
        assert!(!ids.contains(&98304));
        assert_eq!(id_at(0), Some(0));
        assert_eq!(id_at(WIDTH), None);
    }
}
