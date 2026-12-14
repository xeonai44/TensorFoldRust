//! How rows meet lessons in both gate kernels: the decision row scores each
//! router, later rows carry those that clear.
//!
//! Port of `zig/src/living/lesson_route.zig` (121 lines).

use crate::learn_shape;

/// Latch slots: a stream's replay id (a sequence's on CUDA), the trainer's
/// the last.
///
/// Upstream: `lesson_route.zig:4  pub const max_slots`.
pub const MAX_SLOTS: usize = 64;

/// Upstream: `lesson_route.zig:5  pub const max_blocks`.
pub const MAX_BLOCKS: usize = learn_shape::MAX_BLOCKS;

/// Upstream: `lesson_route.zig:6  pub const trainer_slot`.
pub const TRAINER_SLOT: u32 = MAX_SLOTS as u32 - 1;

/// Upstream: `lesson_route.zig:7  pub const max_segments`.
pub const MAX_SEGMENTS: usize = 8;

/// A stream without a decision row: none of its rows carry a lesson.
///
/// Upstream: `lesson_route.zig:10  pub const none`.
pub const NONE: i64 = i32::MAX as i64;

/// Which lessons act on a reply, a bit a block.
///
/// Upstream: `lesson_route.zig:16  pub const Acting`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Acting {
    words: [u64; MAX_BLOCKS / 64],
}

impl Acting {
    /// No lesson acts, as a constant.
    pub const EMPTY: Acting = Acting {
        words: [0; MAX_BLOCKS / 64],
    };

    /// No lesson acts.
    ///
    /// Upstream: `std.bit_set.Integer.empty`.
    pub fn empty() -> Acting {
        Acting::default()
    }

    /// Adds block `b`.
    pub fn set(&mut self, b: usize) {
        self.words[b / 64] |= 1 << (b % 64);
    }

    /// Whether block `b` acts.
    pub fn is_set(&self, b: usize) -> bool {
        self.words[b / 64] & (1 << (b % 64)) != 0
    }

    /// How many blocks act.
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// A training example's decision row and the lessons acting after it
/// (`whole`: on every row, as weight edits do).
///
/// Upstream: `lesson_route.zig:19  pub const Turn`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    pub decide: u32,
    pub bits: Acting,
    pub whole: bool,
}

/// A slot's latch flags (`latch`: u32 [max_slots, max_blocks]) set to `bits`,
/// as a training pass reads them.
///
/// Upstream: `lesson_route.zig:22  pub fn flag`.
pub fn flag(latch: &mut [u32], slot: u32, bits: Acting) {
    let at = slot as usize * MAX_BLOCKS;
    for (f, b) in latch[at..][..MAX_BLOCKS].iter_mut().zip(0..) {
        *f = bits.is_set(b) as u32;
    }
}

/// A training pass over one example's `rows` rows: its latch is set before
/// the pass (the trainer's slot).
///
/// Upstream: `lesson_route.zig:28  pub fn trained`.
pub fn trained(rows: usize, turn: Turn) -> Route {
    let mut r = Route {
        known: 1,
        whole: turn.whole as u32,
        ..Route::default()
    };
    r.add(0, rows, 0, turn.decide as i64, TRAINER_SLOT);
    r
}

/// A pass's routing segments: which rows carry which stream's lessons.
///
/// Upstream: `lesson_route.zig:33  pub const Route`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub count: u32,
    /// 1: every latch was set before the pass, so rows after a decision row
    /// in it may act (training).
    pub known: u32,
    /// 1: lessons edit the weights and act on every row (a training pass's
    /// flagged ones, else all).
    pub whole: u32,
    pub pad: u32,
    pub seg: [[i32; 4]; MAX_SEGMENTS],
}

impl Default for Route {
    fn default() -> Route {
        Route {
            count: 0,
            known: 0,
            whole: 0,
            pad: 0,
            seg: [[0; 4]; MAX_SEGMENTS],
        }
    }
}

/// No segments: no row carries a lesson.
///
/// Upstream: `lesson_route.zig:13  pub const off`.
pub const OFF: Route = Route {
    count: 0,
    known: 0,
    whole: 0,
    pad: 0,
    seg: [[0; 4]; MAX_SEGMENTS],
};

impl Route {
    /// The pass's rows `first`..`first + rows`, a stream's rows from position
    /// `pos`, its decision row at `decide`.
    ///
    /// Upstream: `lesson_route.zig:41  pub fn add`.
    pub fn add(&mut self, first: usize, rows: usize, pos: usize, decide: i64, slot: u32) {
        assert!((self.count as usize) < MAX_SEGMENTS);
        let at: i64 = if decide == NONE {
            NONE
        } else {
            first as i64 + decide - pos as i64
        };
        self.seg[self.count as usize] = [
            i32::try_from(first).expect("a segment row fits i32"),
            i32::try_from(rows).expect("a segment's rows fit i32"),
            at.clamp(-1, NONE) as i32,
            i32::try_from(slot).expect("a slot fits i32"),
        ];
        self.count += 1;
    }

    /// The pass's rows `first`..`first + rows`, a stream past its decision
    /// row: its latch alone decides.
    ///
    /// Upstream: `lesson_route.zig:48  pub fn later`.
    pub fn later(&mut self, first: usize, rows: usize, slot: u32) {
        self.add(first, rows, 1, 0, slot);
    }

    /// Segment s's decision row, when it lies in this pass (then the
    /// stream's latch is set after it).
    ///
    /// Upstream: `lesson_route.zig:53  pub fn decision`.
    pub fn decision(&self, s: usize) -> Option<usize> {
        let g = self.seg[s];
        if g[2] >= g[0] && g[2] < g[0] + g[1] {
            Some(g[2] as usize)
        } else {
            None
        }
    }
}

/// A pass's rows the pocket acts on, segment by segment in pass order: runs
/// of rows between untaught streams' rows.
///
/// Upstream: `lesson_route.zig:61  pub const Runs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Runs {
    /// The open run's first row.
    pub first: usize,
    /// And its rows so far.
    pub rows: usize,
}

impl Runs {
    /// The run a segment of `rows` rows closes, if any: an untaught segment
    /// ends the open run and is left out.
    ///
    /// Upstream: `lesson_route.zig:66  pub fn next`.
    pub fn next(&mut self, rows: usize, untaught: bool) -> Option<[usize; 2]> {
        if !untaught {
            self.rows += rows;
            return None;
        }
        let closed = self.last();
        *self = Runs {
            first: self.first + self.rows + rows,
            rows: 0,
        };
        closed
    }

    /// The open run, once every segment is in.
    ///
    /// Upstream: `lesson_route.zig:78  pub fn last`.
    pub fn last(&self) -> Option<[usize; 2]> {
        if self.rows > 0 {
            Some([self.first, self.rows])
        } else {
            None
        }
    }
}

/// The kept lessons (blocks below `blocks`) whose router scores reach what
/// they need.
///
/// Upstream: `lesson_route.zig:88  pub fn latched`.
pub fn latched(score: &[f32], need: &[f32], blocks: usize) -> Acting {
    let mut bits = Acting::empty();
    for b in 0..blocks {
        if need[b] > 0.0 && score[b] >= need[b] {
            bits.set(b);
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lesson_route.zig:58  test "a stream's rows carry a lesson
    /// only after its decision row"`.
    #[test]
    fn a_streams_rows_carry_a_lesson_after_its_decision_row() {
        let mut r = Route::default();
        r.add(0, 10, 100, 104, 3); // decision at position 104: pass row 4
        r.add(10, 2, 200, 150, 5); // decided in an earlier pass
        r.add(12, 3, 7, NONE, 6);
        assert_eq!(r.decision(0), Some(4));
        assert_eq!(r.decision(1), None);
        assert!(r.seg[1][2] < r.seg[1][0]);
        assert!(r.seg[2][2] >= r.seg[2][0] + r.seg[2][1]);
        assert_eq!(OFF, Route::default());
    }

    /// Upstream: `lesson_route.zig:82  test "the pocket's runs leave out the
    /// rows of streams that read the model as shipped"`.
    #[test]
    fn the_runs_leave_out_untaught_streams() {
        let mut r = Runs::default();
        assert_eq!(r.next(3, false), None);
        assert_eq!(r.next(2, true), Some([0, 3]));
        assert_eq!(r.next(4, true), None);
        assert_eq!(r.next(1, false), None);
        assert_eq!(r.next(2, false), None);
        assert_eq!(r.last(), Some([9, 3]));
        let mut all = Runs::default();
        assert_eq!(all.next(5, true), None);
        assert_eq!(all.last(), None);
    }

    /// Upstream: `lesson_route.zig:97  test "a kept lesson acts on a reply
    /// only once its router score reaches what it needs"`.
    #[test]
    fn a_kept_lesson_acts_once_its_score_reaches_what_it_needs() {
        let mut score = [0f32; MAX_BLOCKS];
        let mut need = [0f32; MAX_BLOCKS];
        score[..4].copy_from_slice(&[2.5, 1.2, 0.0, 3.0]);
        need[..2].copy_from_slice(&[2.0, 1.5]);
        let four = latched(&score, &need, 4);
        assert!(four.is_set(0) && four.count() == 1);
        assert_eq!(latched(&score, &need, 0).count(), 0);

        let latch = &mut [0u32; MAX_SLOTS * MAX_BLOCKS];
        flag(latch, TRAINER_SLOT, four);
        let at = TRAINER_SLOT as usize * MAX_BLOCKS;
        assert_eq!(latch[at], 1);
        assert_eq!(latch[at + 1], 0);

        let t = trained(5, Turn {
            decide: 2,
            bits: four,
            whole: true,
        });
        assert_eq!(t.known, 1);
        assert_eq!(t.whole, 1);
        assert_eq!(t.decision(0), Some(2));
    }
}
