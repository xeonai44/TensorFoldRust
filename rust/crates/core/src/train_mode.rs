//! What a training step does, for both backends' trainers.
//!
//! Port of `zig/src/living/train_mode.zig` (47 lines), in the shared crate
//! under ADR-044's fold-into-the-owner principle.

/// A step's loss, its gradient (and Adam: `learn`), inputs only (`reads`),
/// or the gradient at a nudged row (`target`).
///
/// Upstream: `train_mode.zig:4  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Loss,
    Grad,
    Learn,
    Avoid,
    Seek,
    Project,
    Keys,
    Target,
    Prime,
}

/// Whether a step only reads the site inputs (sketches, projections or
/// keys), with no loss.
///
/// Upstream: `train_mode.zig:7  pub fn reads`.
pub fn reads(mode: Mode) -> bool {
    matches!(
        mode,
        Mode::Avoid | Mode::Seek | Mode::Project | Mode::Keys | Mode::Prime
    )
}

/// Where a `target` step nudges and reads the gradient: three rows, each
/// after its mask's layers, row i's in third i.
///
/// Upstream: `train_mode.zig:15  pub const Nudge`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nudge {
    pub layers: [u64; 3],
    pub rows: [usize; 3],
}

/// The answer's mean loss, and whether each of its tokens was the likeliest
/// at its row.
///
/// Upstream: `train_mode.zig:18  pub const Result`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Result {
    pub loss: f32,
    pub recalled: bool,
}

/// A pass's sequence: tokens, answer start, decision row, pocket scale,
/// nudges, and `skip` rows from prefix `slot`.
///
/// Upstream: `train_mode.zig:21  pub const Seq`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seq<'a> {
    pub ids: &'a [u32],
    pub start: usize,
    pub decide: usize,
    pub scale: f32,
    pub nudge: Nudge,
    pub skip: usize,
    pub slot: u32,
}

impl<'a> Default for Seq<'a> {
    fn default() -> Seq<'a> {
        Seq {
            ids: &[],
            start: 0,
            decide: 0,
            scale: 1.0,
            nudge: Nudge::default(),
            skip: 0,
            slot: 0,
        }
    }
}

/// Where each sequence of a pass sits: its first row, its rows (ids less the
/// last and the skipped), its prefix.
///
/// Upstream: `train_mode.zig:24  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub rows: usize,
    pub skip: usize,
    pub slot: u32,
}

impl Span {
    /// The pass's row holding the sequence's row `r` (`r` at least `skip`).
    ///
    /// Upstream: `train_mode.zig:31  pub fn row`.
    pub fn row(self, r: usize) -> usize {
        self.at + r - self.skip
    }
}

/// A sequence's rows that predict its answer: the first in the pass, where
/// they sit among the head's rows, how many.
///
/// Upstream: `train_mode.zig:37  pub const Answer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Answer {
    pub first: usize,
    pub at: usize,
    pub rows: usize,
}

/// Each sequence's answer rows, packed for the head (no other row's loss or
/// gradient there is anything but zero); returns how many were packed.
///
/// Upstream: `train_mode.zig:40  pub fn answers`.
pub fn answers(seqs: &[Seq<'_>], spans: &[Span], out: &mut [Answer]) -> usize {
    let mut at: usize = 0;
    for ((sq, sp), a) in seqs.iter().zip(spans).zip(out.iter_mut()) {
        *a = Answer {
            first: sp.row(sq.start - 1),
            at,
            rows: sq.ids.len() - sq.start,
        };
        at += a.rows;
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the reading modes, the span
    /// arithmetic and the packed answers.
    #[test]
    fn the_reading_modes_the_span_row_and_the_answer_pack() {
        for mode in [
            Mode::Avoid,
            Mode::Seek,
            Mode::Project,
            Mode::Keys,
            Mode::Prime,
        ] {
            assert!(reads(mode), "{mode:?}");
        }
        for mode in [Mode::Loss, Mode::Grad, Mode::Learn, Mode::Target] {
            assert!(!reads(mode), "{mode:?}");
        }

        let span = Span {
            at: 10,
            rows: 4,
            skip: 2,
            slot: 0,
        };
        assert_eq!(span.row(2), 10);
        assert_eq!(span.row(3), 11);

        let first = Seq {
            ids: &[1, 2, 3, 4],
            start: 2,
            ..Seq::default()
        };
        let second = Seq {
            ids: &[5, 6, 7],
            start: 1,
            ..Seq::default()
        };
        let spans = [
            Span {
                at: 5,
                skip: 1,
                ..Span::default()
            },
            Span {
                at: 20,
                ..Span::default()
            },
        ];
        let mut out = [Answer::default(); 2];
        assert_eq!(answers(&[first, second], &spans, &mut out), 4);
        assert_eq!(
            out,
            [
                Answer {
                    first: 5,
                    at: 0,
                    rows: 2
                },
                Answer {
                    first: 20,
                    at: 2,
                    rows: 2
                },
            ]
        );
    }
}
