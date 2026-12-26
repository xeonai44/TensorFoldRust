//! Shared refreshing CUDA graphs for native decode windows; live arguments are
//! recorded on every hit.
//!
//! Port of `zig/src/families/inkling2/loop_graphs.zig` (101 lines). The pure
//! topology key (`Key`, `key_of`) is ported. The CUDA graph cache (`Graphs`,
//! `run`, `release`, `deinit`, `cuda.graph_cache`) stays a documented
//! GPU/runtime gap.

/// The most cached graphs (upstream `loop_graphs.zig:6  pub const max_graphs`).
pub const MAX_GRAPHS: usize = 8;

/// A topology identity, not a value one: positions, token IDs, tile counts and
/// page tables are staged again every hit
/// (upstream `loop_graphs.zig:8  pub const Key`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub widths: [u8; 16],
    pub slots: [u8; 16],
    pub streams: u8,
    pub head0: u8,
    pub heads: u8,
    pub record: bool,
    pub dspark: bool,
    pub dflash: bool,
}

/// What `key_of` reads from a part: its row count and slot
/// (upstream `loop_graphs.zig:21  fn keyOf`'s `anytype`).
pub trait PartView {
    fn n(&self) -> usize;
    fn slot(&self) -> usize;
}

impl PartView for crate::loop_round::Part {
    fn n(&self) -> usize {
        self.n
    }

    fn slot(&self) -> usize {
        self.slot
    }
}

/// Decoding keeps at most sixteen rows per chain and 128 total; wider prompt
/// shapes stay direct (upstream `loop_graphs.zig:21  pub fn keyOf`).
#[must_use]
pub fn key_of<P: PartView>(
    parts: &[P],
    head0: usize,
    heads: usize,
    record: bool,
    dspark: bool,
    dflash: bool,
) -> Option<Key> {
    if parts.is_empty() || parts.len() > 16 || heads == 0 || head0 > 127 || heads > 128 {
        return None;
    }
    let mut key = Key {
        streams: parts.len() as u8,
        head0: head0 as u8,
        heads: heads as u8,
        record,
        dspark,
        dflash,
        ..Key::default()
    };
    let mut total: usize = 0;
    for (i, p) in parts.iter().enumerate() {
        let n = p.n();
        let slot = p.slot();
        if n == 0 || n > 16 || slot >= 16 {
            return None;
        }
        key.widths[i] = n as u8;
        key.slots[i] = slot as u8;
        total += n;
    }
    if total > 128 || head0 + heads > total {
        return None;
    }
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Part {
        slot: usize,
        n: usize,
        p0: usize,
    }

    impl PartView for Part {
        fn n(&self) -> usize {
            self.n
        }

        fn slot(&self) -> usize {
            self.slot
        }
    }

    /// Mirrors `loop_graphs.zig:82  test "Inkling decode graphs distinguish chain width, order, head range, record and tap modes"`.
    #[test]
    fn inkling_decode_graphs_distinguish_chain_width_order_head_range_record_and_tap_modes() {
        let mut parts = [
            Part {
                slot: 2,
                n: 1,
                p0: 10,
            },
            Part {
                slot: 0,
                n: 4,
                p0: 100,
            },
        ];
        let a = key_of(&parts, 0, 5, true, false, false).unwrap();
        parts[0].p0 += 1;
        assert_eq!(a, key_of(&parts, 0, 5, true, false, false).unwrap());
        assert_ne!(a, key_of(&parts, 1, 4, true, false, false).unwrap());
        assert_ne!(a, key_of(&parts, 0, 5, false, false, false).unwrap());
        assert_ne!(a, key_of(&parts, 0, 5, true, true, false).unwrap());
        assert_ne!(a, key_of(&parts, 0, 5, true, false, true).unwrap());
        parts.swap(0, 1);
        assert_ne!(a, key_of(&parts, 0, 5, true, false, false).unwrap());
        parts[0].n = 17;
        assert_eq!(None, key_of(&parts, 0, 5, true, false, false));
        parts[0].n = 0;
        assert_eq!(None, key_of(&parts, 0, 5, true, false, false));
        let mut wide = [Part {
            slot: 0,
            n: 16,
            p0: 0,
        }; 9];
        wide[8].n = 1;
        assert_eq!(None, key_of(&wide, 0, 128, true, false, false));
    }
}
