//! Captured launch geometry, separate from the live counts read through the
//! staged device tables.
//!
//! Port of `zig/src/families/qwen3_5/cuda_shapes.zig` (202 lines) and its six
//! host tests, plus the `cuda_round.variant` rows bucket it reads. The device
//! `launch`/graph capture body stays with the recorded device walks.

use std::hash::Hash;

use crate::cuda_mtp_memory::{MAX_SEGS, MOST_VERIFY, MOST_WINDOW_ROWS};

/// A forward's rows at most (`cuda_round.zig:7  pub const max_rows`).
pub const ROUND_MAX_ROWS: usize = 8192;

/// A pipeline stage's piece of the forward (`cuda_stage_forward.zig:14
/// pub const Part`; `whole` is one engine).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Part {
    #[default]
    Whole,
    Layers,
    Head,
}

/// A window's rows bucket (`cuda_round.zig:57  pub fn variant`).
#[must_use]
pub fn variant(peak: usize) -> usize {
    if peak <= 1 {
        1
    } else if peak <= 2 {
        2
    } else if peak <= 4 {
        4
    } else if peak <= 8 {
        8
    } else {
        16
    }
}

/// Upstream: `cuda_shapes.zig:9  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    /// a prompt chunk's rows (up to max_rows, never captured), or a window bucket
    pub total: u16,
    pub nseg: u8,
    pub record: bool,
    pub prompt: bool,
    pub taps: bool,
    pub slots: u8,
    pub hidden: bool,
    /// a readout piece: every row through the last layer and the final norm, no head
    pub rows: bool,
    pub paged: bool,
    pub mt2: bool,
    /// TF_QWEN_DECODE_W2: tf_q35_attn_rows8_w2_whole in place of tf_q35_attn_rows8_whole
    pub w2: bool,
    /// a paged forward whose streams share pages (Seg.share): the rows kernels' join variants
    pub join: bool,
    /// a prompt chunk nothing reads: its last layer stops at the state writes
    pub unread: bool,
    /// In a MTP prompt cut, rows before this local index are not consumed by the drafter.
    pub tap_from: Option<usize>,
    /// A pipeline stage's piece of the forward; one engine runs the whole.
    pub part: Part,
}

impl Shape {
    /// Upstream: `cuda_shapes.zig:26  pub fn init`.
    ///
    /// # Panics
    /// When rows/segments are outside the admitted bounds (upstream
    /// `std.debug.assert`).
    #[must_use]
    pub fn init(rows: usize, segments: usize, record: bool, taps: bool, slots: u8) -> Shape {
        assert!(
            rows > 0
                && rows <= if record { MOST_VERIFY } else { ROUND_MAX_ROWS }
                && segments > 0
                && segments <= rows,
            "invalid Qwen launch shape"
        );
        let bucket = if rows == 1 {
            1
        } else if rows <= 4 {
            4
        } else if rows <= 8 {
            8
        } else {
            align_forward(rows, 16)
        };
        let windows = segments.next_power_of_two();
        Shape {
            total: if record { bucket } else { rows } as u16,
            nseg: if record { windows } else { segments } as u8,
            record,
            prompt: !record,
            taps,
            slots,
            hidden: false,
            rows: false,
            paged: false,
            mt2: false,
            w2: false,
            join: false,
            unread: false,
            tap_from: None,
            part: Part::Whole,
        }
    }

    /// Upstream: `cuda_shapes.zig:33  pub fn key`.
    #[must_use]
    pub fn key(&self) -> u64 {
        // Captured shapes only: prompt tap_from is live; a window bucket's rows
        // fit the low byte.
        let low = u32::from(self.total as u8)
            | (u32::from(self.nseg) << 8)
            | (u32::from(self.record) << 16)
            | (u32::from(self.prompt) << 17)
            | (u32::from(self.taps) << 18)
            | (u32::from(self.slots) << 19)
            | (u32::from(self.hidden) << 27)
            | (u32::from(self.paged) << 28)
            | (u32::from(self.mt2) << 29)
            | (u32::from(self.rows) << 30)
            | (u32::from(self.part == Part::Head) << 31);
        u64::from(low) | (u64::from(self.join) << 32) | (u64::from(self.w2) << 33)
    }
}

fn align_forward(x: usize, to: usize) -> usize {
    let rem = x % to;
    if rem == 0 { x } else { x + (to - rem) }
}

/// MT2's bound for 2-16 rows; `cuda_mt2.rowsThrough` moves it for a whole
/// cache (`cuda_shapes.zig:45  pub const mt2_rows_through`).
pub const MT2_ROWS_THROUGH: usize = 131_071;

/// The MT2/w2 tile flags a window's dispatch reads
/// (`cuda_mt2.zig`/`cuda_engine.zig` options as an anytype upstream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mt2 {
    pub enabled: bool,
    pub w2: bool,
    pub many: usize,
}

/// The measured FP8 row-tile envelope: 8,192+ cached tokens; 2-16 rows
/// through `many` cached; prompt tiles unchanged
/// (`cuda_shapes.zig:49  pub fn useMt2`).
#[must_use]
pub fn use_mt2(
    qualified: bool,
    fp8: bool,
    prompt: bool,
    rows: usize,
    segments: usize,
    cached: usize,
    many: usize,
) -> bool {
    qualified
        && fp8
        && !prompt
        && segments == 1
        && rows > 0
        && cached >= 8192
        && (rows == 1 || (rows <= 16 && cached <= many))
}

/// A window's tile flags as `cuda_engine.zig`'s forward sets them: MT2
/// (`mt2.enabled`), then w2 outside it (`mt2.w2`)
/// (`cuda_shapes.zig:55  pub fn useTiles`).
pub fn use_tiles(
    s: &mut Shape,
    mt2: Mt2,
    fp8: bool,
    prompt: bool,
    rows: usize,
    segments: usize,
    cached: usize,
) {
    s.mt2 = use_mt2(
        mt2.enabled,
        fp8,
        prompt,
        rows,
        segments,
        cached,
        if s.paged { MT2_ROWS_THROUGH } else { mt2.many },
    );
    s.w2 = use_w2(
        mt2.w2, fp8, prompt, rows, segments, s.paged, s.mt2, cached,
    );
}

/// TF_QWEN_DECODE_W2 outside MT2: 6-10 rows, one stream, a whole fp8 cache of
/// 139,264+ tokens (no slower on 170 SMs)
/// (`cuda_shapes.zig:61  pub fn useW2`).
#[must_use]
#[allow(clippy::too_many_arguments, reason = "mirrors upstream useW2's dispatch flags")]
pub fn use_w2(
    on: bool,
    fp8: bool,
    prompt: bool,
    rows: usize,
    segments: usize,
    paged: bool,
    mt2: bool,
    cached: usize,
) -> bool {
    on && fp8
        && !prompt
        && !paged
        && !mt2
        && segments == 1
        && (6..=10).contains(&rows)
        && cached >= 139_264
}

/// Upstream's `cuda_shapes.zig` tests read `Round.most_verify`,
/// `Round.most_window`, `Round.max_segs`; keep the constants visible here.
pub const MOST_VERIFY_ROWS: usize = MOST_VERIFY;
pub const MOST_WINDOW: usize = MOST_WINDOW_ROWS;
pub const MAX_SEGMENTS: usize = MAX_SEGS;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    /// Mirrors `cuda_shapes.zig:71` test "MT2 dispatch sets the tile first and
    /// w2 only outside it, a paged cache within 131,071".
    #[test]
    fn mt2_dispatch_sets_tile_first_and_w2_outside() {
        let narrow = Mt2 {
            enabled: true,
            w2: true,
            many: MT2_ROWS_THROUGH,
        };
        let wide = Mt2 {
            enabled: true,
            w2: false,
            many: 262144,
        };
        let mut s = Shape::init(8, 1, true, false, 1);
        use_tiles(&mut s, narrow, true, false, 8, 1, 100000);
        assert!(s.mt2 && !s.w2);
        use_tiles(&mut s, narrow, true, false, 8, 1, 200000);
        assert!(!s.mt2 && s.w2);
        for rows in [2usize, 8, 16] {
            for n in [131072usize, 200000, 262144] {
                use_tiles(&mut s, wide, true, false, rows, 1, n);
                assert!(s.mt2 && !s.w2);
            }
        }
        s.paged = true;
        for m in [narrow, wide] {
            for rows in [8usize, 16] {
                use_tiles(&mut s, m, true, false, rows, 1, 200000);
                assert!(!s.mt2 && !s.w2);
                use_tiles(&mut s, m, true, false, rows, 1, 131071);
                assert!(s.mt2 && !s.w2);
            }
        }
        use_tiles(
            &mut s,
            Mt2 {
                enabled: false,
                w2: false,
                many: MT2_ROWS_THROUGH,
            },
            true,
            false,
            1,
            1,
            9000,
        );
        assert!(!s.mt2 && !s.w2);
    }

    /// Mirrors `cuda_shapes.zig:99` test "w2 dispatch keeps its envelope and
    /// its own graph identity".
    #[test]
    fn w2_dispatch_envelope_and_graph_identity() {
        let before = Shape::init(8, 1, true, false, 1);
        let mut after = before;
        after.w2 = true;
        assert_eq!(1u64 << 33, before.key() ^ after.key());
        for rows in [6usize, 7, 8, 9, 10] {
            for n in [139264usize, 140000, 262144] {
                assert!(use_w2(true, true, false, rows, 1, false, false, n));
            }
        }
        for rows in [0usize, 1, 5, 11, 16] {
            assert!(!use_w2(true, true, false, rows, 1, false, false, 200000));
        }
        assert!(!use_w2(true, true, false, 8, 1, false, false, 139263));
        assert!(!use_w2(false, true, false, 8, 1, false, false, 200000));
        assert!(!use_w2(true, false, false, 8, 1, false, false, 200000));
        assert!(!use_w2(true, true, true, 8, 1, false, false, 200000));
        assert!(!use_w2(true, true, false, 8, 2, false, false, 200000));
        assert!(!use_w2(true, true, false, 8, 1, true, false, 200000));
        assert!(!use_w2(true, true, false, 8, 1, false, true, 200000));
    }

    /// Mirrors `cuda_shapes.zig:115` test "MT2 dispatch keeps context
    /// boundaries and graph identities separate".
    #[test]
    fn mt2_dispatch_boundaries_and_identity() {
        let before = Shape::init(16, 1, true, false, 1);
        let mut after = before;
        after.mt2 = true;
        assert_eq!(1u64 << 29, before.key() ^ after.key());
        for n in [8192usize, 32768, 65535, 65536, 131071] {
            assert!(use_mt2(true, true, false, 16, 1, n, MT2_ROWS_THROUGH));
        }
        for n in [0usize, 8191, 131072] {
            assert!(!use_mt2(true, true, false, 16, 1, n, MT2_ROWS_THROUGH));
        }
        for n in [0usize, 1, 512, 8191] {
            assert!(!use_mt2(true, true, false, 1, 1, n, MT2_ROWS_THROUGH));
        }
        for n in [8192usize, 32768, 131071, 131072, 262144] {
            assert!(use_mt2(true, true, false, 1, 1, n, MT2_ROWS_THROUGH));
        }
        assert!(!use_mt2(false, true, false, 16, 1, 8192, MT2_ROWS_THROUGH));
        assert!(!use_mt2(true, false, false, 16, 1, 8192, MT2_ROWS_THROUGH));
        assert!(!use_mt2(true, true, true, 16, 1, 8192, MT2_ROWS_THROUGH));
        assert!(!use_mt2(true, true, false, 16, 2, 8192, MT2_ROWS_THROUGH));
        assert!(!use_mt2(true, true, false, 17, 1, 8192, MT2_ROWS_THROUGH));
        assert!(!use_mt2(true, true, false, 17, 1, 65536, MT2_ROWS_THROUGH));
        for n in [131072usize, 147456, 262144] {
            for rows in [2usize, 8, 16] {
                assert!(use_mt2(true, true, false, rows, 1, n, 262144));
            }
        }
        assert!(!use_mt2(true, true, false, 17, 1, 200000, 262144));
        assert!(!use_mt2(true, true, false, 16, 1, 8191, 262144));
    }

    /// Mirrors `cuda_shapes.zig:146` test "Qwen stage: the head piece keys its
    /// own graph, apart from the layers' and the whole model's".
    #[test]
    fn head_part_keys_its_own_graph() {
        for rows in [1usize, 5, 16, 64] {
            for slots in [1u8, 16] {
                for bits in 0..4 {
                    let mut whole = Shape::init(rows, 1, true, false, slots);
                    whole.paged = bits & 1 != 0;
                    whole.mt2 = bits & 2 != 0;
                    let mut layers = whole;
                    layers.part = Part::Layers;
                    let mut head = whole;
                    head.part = Part::Head;
                    assert_eq!(1u64 << 31, head.key() ^ whole.key());
                    assert_eq!(1u64 << 31, head.key() ^ layers.key());
                }
            }
        }
    }

    /// Mirrors `cuda_shapes.zig:161` test "one-row and 2-8-row windows take the
    /// smaller buckets".
    #[test]
    fn small_window_buckets() {
        assert_eq!(1, Shape::init(1, 1, true, false, 1).total);
        for rows in [2usize, 3, 4] {
            assert_eq!(4, Shape::init(rows, 1, true, false, 1).total);
        }
        for rows in [5usize, 6, 7, 8] {
            assert_eq!(8, Shape::init(rows, 1, true, false, 1).total);
        }
        for rows in [9usize, 16] {
            assert_eq!(16, Shape::init(rows, 1, true, false, 1).total);
        }
        for rows in [17usize, 32] {
            assert_eq!(32, Shape::init(rows, 1, true, false, 1).total);
        }
        let four = Shape::init(4, 4, true, false, 1);
        assert_eq!(4, four.total);
        assert_eq!(4, four.nseg);
    }

    /// Mirrors `cuda_shapes.zig:176` test "every captured verify shape keys its
    /// own graph: a shape after another never replays the other's (#2138)".
    #[test]
    fn every_captured_verify_shape_keys_its_own_graph() {
        let mut keys: HashMap<u64, Shape> = HashMap::new();
        let mut distinct: HashSet<Shape> = HashSet::new();
        let variants = [1u8, 2, 4, 8, 16]; // every slot count a window's register peak gives
        for peak in 1..=MOST_WINDOW_ROWS {
            assert!(variants.contains(&(variant(peak) as u8)));
        }
        for rows in 1..=MOST_VERIFY {
            for segments in 1..=rows.min(MAX_SEGS) {
                for taps in [false, true] {
                    for &slots in &variants {
                        for bits in 0..32 {
                            let mut s = Shape::init(rows, segments, true, taps, slots);
                            s.hidden = bits & 1 != 0;
                            s.paged = bits & 2 != 0;
                            s.mt2 = bits & 4 != 0;
                            s.join = bits & 8 != 0;
                            s.w2 = bits & 16 != 0;
                            distinct.insert(s);
                            let k = s.key();
                            if let Some(prev) = keys.insert(k, s) {
                                assert_eq!(prev, s);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(distinct.len(), keys.len());
        assert!(keys.len() > 1000);
    }
}
