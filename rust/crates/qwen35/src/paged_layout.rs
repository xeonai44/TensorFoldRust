//! Host page geometry and byte offsets for Qwen3.5-2B's paged keys and
//! attention, taken from `zig/src/families/qwen3_5/paged_test.zig` (154
//! lines): `D`/`kv_heads`/`query_heads`/`page`/`layers` (`:6`–`:10`),
//! `page_bytes` (`:11`), `layer` (`:12`), `part` (`:14`), the per-shape
//! capacity/page/table/window arithmetic (`:60`–`:69`, `:123`, `:128`–`:130`)
//! and the row offset `at` (`:85`, `:119`).
//!
//! Labelled adaptations: the upstream walk is a Metal device comparison of the
//! contiguous and paged kernels (`:39`–`:153`). That test has no GPU on the
//! host; this module keeps its host-safe arithmetic and its per-shape table
//! invariants, and the mirrored walk simulates the two copies' offsets into
//! plain byte vectors instead of Metal buffers/pipelines/kernels. The device
//! buffer allocation, pipeline compilation, dispatches and byte-for-byte
//! kernel comparison stay Metal gaps. Page tables and row offsets are checked
//! (returning `None` past a short table or on overflow) instead of indexing
//! out of bounds.

/// Head width (`paged_test.zig:6`).
pub const D: usize = 256;
/// Key/value heads (`paged_test.zig:7`).
pub const KV_HEADS: usize = 2;
/// Query heads (`paged_test.zig:8`).
pub const QUERY_HEADS: usize = 8;
/// Tokens per page, TF_PAGE_TOKENS (`paged_test.zig:9`).
pub const PAGE: usize = 256;
/// Attention layers a page holds (`paged_test.zig:10`).
pub const LAYERS: usize = 6;
/// Bytes one arena page holds (`paged_test.zig:11`).
pub const PAGE_BYTES: u64 = (LAYERS * 2 * KV_HEADS * PAGE * D * 2) as u64;
/// A layer past the first, so its part's offset counts (`paged_test.zig:12`).
pub const LAYER: usize = 3;

/// The byte offset of `values`' part inside one page: keys then values for
/// each layer, layer `LAYER` (`paged_test.zig:14`).
#[must_use]
pub fn part(values: bool) -> usize {
    (LAYER * 2 + usize::from(values)) * KV_HEADS * PAGE * D * 2
}

/// Per-shape capacities and table sizes the upstream walk computes for a
/// `(len, rows)` stream shape (`paged_test.zig:61`–`:69`, `:123`, `:128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Rows already in the cache.
    pub len: usize,
    /// Rows this forward adds.
    pub rows: usize,
    /// Cache rows plus the three-row slack (`:63`).
    pub cap: usize,
    /// Page-table entries (`:64`).
    pub npages: usize,
    /// Pages the arena holds, table pages plus three (`:65`).
    pub arena_pages: usize,
    /// Attention chunks of 128 rows over all rows so far (`:123`).
    pub nch: usize,
    /// Attention output slots: query heads * rows * chunks (`:128`).
    pub slots: usize,
}

impl Layout {
    /// The four capacity numbers for one `(len, rows)` shape.
    #[must_use]
    pub fn of(len: usize, rows: usize) -> Layout {
        let cap = len.saturating_add(rows).saturating_add(3);
        let npages = cap.div_ceil(PAGE);
        let arena_pages = npages.saturating_add(3);
        let nch = len.saturating_add(rows).saturating_add(127) / 128;
        let slots = QUERY_HEADS.saturating_mul(rows).saturating_mul(nch);
        Layout {
            len,
            rows,
            cap,
            npages,
            arena_pages,
            nch,
            slots,
        }
    }

    /// The page table's bytes (`paged_test.zig:70`): one u32 per entry.
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.npages * 4
    }

    /// The arena's bytes (`paged_test.zig:73`).
    #[must_use]
    pub fn arena_bytes(&self) -> usize {
        self.arena_pages * (PAGE_BYTES as usize)
    }

    /// The contiguous cache's bytes per key or value table
    /// (`paged_test.zig:76`–`:79`).
    #[must_use]
    pub fn contiguous_bytes(&self) -> usize {
        KV_HEADS * self.cap * D * 2
    }

    /// The eight attention dims (`paged_test.zig:127`).
    #[must_use]
    pub fn attention_dims(&self) -> [i32; 8] {
        [
            self.len as i32,
            self.rows as i32,
            self.cap as i32,
            self.nch as i32,
            0,
            self.rows as i32,
            0,
            0,
        ]
    }

    /// The three attention output buffer sizes (`paged_test.zig:130`):
    /// two `slots * 4` partial buffers and one `slots * D * 4` value buffer.
    #[must_use]
    pub fn output_bytes(&self) -> [usize; 3] {
        [self.slots * 4, self.slots * 4, self.slots * D * 4]
    }
}

/// The paged byte offset of row `pos` for a head and key/value part
/// (`paged_test.zig:85`, `:119`): `ids[pos / page] * page_bytes + part +
/// (head * page + pos % page) * D * 2`.
///
/// Returns `None` when `ids` has no entry for the row's page, `head` is not a
/// key/value head, or the arithmetic overflows.
#[must_use]
pub fn row_offset(ids: &[u32], pos: usize, values: bool, head: usize) -> Option<usize> {
    if head >= KV_HEADS {
        return None;
    }
    let page_id = usize::try_from(*ids.get(pos / PAGE)?).ok()?;
    let base = page_id
        .checked_mul(PAGE_BYTES as usize)?
        .checked_add(part(values))?;
    let within = head
        .checked_mul(PAGE)?
        .checked_add(pos % PAGE)?
        .checked_mul(D)?
        .checked_mul(2)?;
    base.checked_add(within)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's four stream shapes (`paged_test.zig:60`).
    const SHAPES: [(usize, usize); 4] = [(700, 9), (255, 2), (0, 16), (1024, 1)];

    /// A deterministic Fisher-Yates permutation of `0..n` (the test-local
    /// stand-in for Zig's `rnd.shuffle(u32, ids)` at `:69`; the invariant is
    /// the same, the RNG stream is not).
    fn shuffled(n: usize, seed: u64) -> Vec<u32> {
        let mut ids: Vec<u32> = (0..n as u32).collect();
        let mut state = seed;
        for i in (1..n).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((state >> 33) as usize) % (i + 1);
            ids.swap(i, j);
        }
        ids
    }

    /// Port-added: pins the upstream constants, part offsets and the four
    /// shape-table rows (`:60`–`:69`, `:123`, `:128`–`:130`).
    #[test]
    fn paged_geometry_constants_and_shape_table_match_upstream() {
        assert_eq!(PAGE_BYTES, 3_145_728);
        assert_eq!(part(false), 1_572_864);
        assert_eq!(part(true), 1_835_008);
        assert_eq!(part(false) - LAYER * 2 * KV_HEADS * PAGE * D * 2, 0);
        assert!(part(true) + KV_HEADS * PAGE * D * 2 <= PAGE_BYTES as usize);
        assert_eq!(part(false) / (KV_HEADS * PAGE * D * 2), 6);
        assert_eq!(part(true) / (KV_HEADS * PAGE * D * 2), 7);

        let expected = [
            ((700, 9), 712, 3, 6, 6, 432),
            ((255, 2), 260, 2, 5, 3, 48),
            ((0, 16), 19, 1, 4, 1, 128),
            ((1024, 1), 1028, 5, 8, 9, 72),
        ];
        for ((len, rows), cap, npages, arena_pages, nch, slots) in expected {
            let l = Layout::of(len, rows);
            assert_eq!(l.len, len);
            assert_eq!(l.rows, rows);
            assert_eq!(l.cap, cap, "shape {len}/{rows}");
            assert_eq!(l.npages, npages, "shape {len}/{rows}");
            assert_eq!(l.arena_pages, arena_pages, "shape {len}/{rows}");
            assert_eq!(l.nch, nch, "shape {len}/{rows}");
            assert_eq!(l.slots, slots, "shape {len}/{rows}");
            assert_eq!(l.table_bytes(), npages * 4);
            assert_eq!(l.arena_bytes(), arena_pages * PAGE_BYTES as usize);
            assert_eq!(l.contiguous_bytes(), KV_HEADS * cap * D * 2);
            assert_eq!(
                l.attention_dims(),
                [
                    len as i32,
                    rows as i32,
                    cap as i32,
                    nch as i32,
                    0,
                    rows as i32,
                    0,
                    0
                ]
            );
            assert_eq!(l.output_bytes(), [slots * 4, slots * 4, slots * D * 4]);
        }
    }

    /// Mirrors the host-safe arithmetic of `paged_test.zig:60`–`:121`: for
    /// every stream shape, a shuffled page table maps contiguous cache rows
    /// and new window rows to the same page offsets; stale arena bytes stay
    /// untouched. The kernel dispatches/device comparisons are excluded.
    #[test]
    fn shuffled_page_table_offsets_match_contiguous_rows_and_leave_stale_bytes() {
        for (shape_index, (len, rows)) in SHAPES.into_iter().enumerate() {
            let l = Layout::of(len, rows);
            let arena_pages = l.arena_pages;
            let ids = shuffled(arena_pages, 35 + shape_index as u64);
            // The whole arena id range is permuted; the table holds the first npages.
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..arena_pages as u32).collect::<Vec<_>>());
            let table: Vec<u32> = ids[..l.npages].to_vec();
            assert!(table.iter().all(|&id| (id as usize) < arena_pages));
            let table_bytes: Vec<u8> = table.iter().flat_map(|id| id.to_le_bytes()).collect();
            assert_eq!(table_bytes.len(), l.table_bytes());

            // Contiguous cache rows before `len`, with distinct bytes per row.
            let per_row = D * 2;
            let mut kc = vec![0u8; l.contiguous_bytes()];
            let mut vc = vec![0u8; l.contiguous_bytes()];
            for head in 0..KV_HEADS {
                for pos in 0..l.cap {
                    let at = (head * l.cap + pos) * per_row;
                    for b in 0..per_row {
                        kc[at + b] = ((at + b) % 251) as u8;
                        vc[at + b] = ((at + b + 17) % 251) as u8;
                    }
                }
            }
            // The stream's window input rows.
            let mut kin = vec![0u8; rows * KV_HEADS * D * 2];
            let mut vin = vec![0u8; rows * KV_HEADS * D * 2];
            for (i, b) in kin.iter_mut().enumerate() {
                *b = ((i + 3) % 197) as u8;
            }
            for (i, b) in vin.iter_mut().enumerate() {
                *b = ((i + 29) % 211) as u8;
            }

            // Stale bytes outside the stream's rows (:75).
            let mut arena = vec![0xA5u8; l.arena_bytes()];

            // Prefill copies rows before `len` into the shuffled pages (:84–:87).
            for pos in 0..len {
                for head in 0..KV_HEADS {
                    for (values, src) in [(false, &kc), (true, &vc)] {
                        let at = row_offset(&table, pos, values, head)
                            .expect("row maps inside the table");
                        assert_eq!(
                            at,
                            ids[pos / PAGE] as usize * PAGE_BYTES as usize
                                + part(values)
                                + (head * PAGE + pos % PAGE) * D * 2
                        );
                        let from = (head * l.cap + pos) * per_row;
                        assert!(at + per_row <= arena.len());
                        arena[at..at + per_row].copy_from_slice(&src[from..from + per_row]);
                    }
                }
            }
            // Every prefilled row matches its contiguous source.
            for pos in 0..len {
                for head in 0..KV_HEADS {
                    for (values, src) in [(false, &kc), (true, &vc)] {
                        let at = row_offset(&table, pos, values, head).unwrap();
                        let from = (head * l.cap + pos) * per_row;
                        assert_eq!(
                            &arena[at..at + per_row],
                            &src[from..from + per_row],
                            "shape {len}/{rows} pos {pos} head {head} values {values}"
                        );
                    }
                }
            }
            // Layers other than `LAYER` are untouched stale bytes (:12, :75).
            for page in 0..arena_pages {
                let base = page * PAGE_BYTES as usize;
                assert_eq!(arena[base], 0xA5);
                assert!(
                    arena[base..base + LAYER * 2 * KV_HEADS * PAGE * D * 2]
                        .iter()
                        .all(|&b| b == 0xA5)
                );
            }

            // The paged key/value kernel writes the window rows at the same
            // offsets (:95–:114); simulate that write from the same inputs.
            for pos in len..len + rows {
                let w = pos - len;
                for head in 0..KV_HEADS {
                    for (values, src) in [(false, &kin), (true, &vin)] {
                        let at = row_offset(&table, pos, values, head).unwrap();
                        let from = (head * rows + w) * per_row;
                        arena[at..at + per_row].copy_from_slice(&src[from..from + per_row]);
                    }
                }
            }
            for pos in len..len + rows {
                let w = pos - len;
                for head in 0..KV_HEADS {
                    for (values, src) in [(false, &kin), (true, &vin)] {
                        let at = row_offset(&table, pos, values, head).unwrap();
                        let from = (head * rows + w) * per_row;
                        assert_eq!(
                            &arena[at..at + per_row],
                            &src[from..from + per_row],
                            "window {len}/{rows} pos {pos}"
                        );
                    }
                }
            }
            // The first unwritten position past the window stays stale.
            let next = len + rows;
            if next < l.cap {
                let stale = row_offset(&table, next, false, 0).unwrap();
                assert!(arena[stale..stale + per_row].iter().all(|&b| b == 0xA5));
            }

            // Short tables and out-of-range heads refuse instead of indexing.
            assert_eq!(row_offset(&[], 0, false, 0), None);
            assert_eq!(row_offset(&table, len + rows + PAGE, false, 0), None);
            assert_eq!(row_offset(&table, 0, false, KV_HEADS), None);
            // Table bytes are the little-endian u32 page ids.
            for (i, id) in table.iter().enumerate() {
                let b = &table_bytes[i * 4..i * 4 + 4];
                assert_eq!(u32::from_le_bytes([b[0], b[1], b[2], b[3]]), *id);
            }
        }
    }
}
