//! What a training step does, for both backends' trainers.
//!
//! Port of `zig/src/living/train_mode.zig` (47 lines).

/// A step's loss, its gradient (and Adam: `learn`), inputs only (`reads`), or
/// the gradient at a nudged row (`target`).
///
/// Upstream: `train_mode.zig:3  pub const Mode`.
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
/// Upstream: `train_mode.zig:6  pub fn reads`.
pub fn reads(mode: Mode) -> bool {
    matches!(
        mode,
        Mode::Avoid | Mode::Seek | Mode::Project | Mode::Keys | Mode::Prime
    )
}

/// Where a `target` step nudges and reads the gradient: three rows, each
/// after its mask's layers, row i's in third i.
///
/// Upstream: `train_mode.zig:12  pub const Nudge`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nudge {
    pub layers: [u64; 3],
    pub rows: [usize; 3],
}

/// The answer's mean loss, and whether each of its tokens was the likeliest
/// at its row.
///
/// Upstream: `train_mode.zig:15  pub const Result`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Result {
    pub loss: f32,
    pub recalled: bool,
}

/// A pass's sequence: tokens, answer start, decision row, pocket scale,
/// nudges, and `skip` rows from prefix `slot`.
///
/// Upstream: `train_mode.zig:18  pub const Seq`.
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

impl Default for Seq<'static> {
    fn default() -> Seq<'static> {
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
/// Upstream: `train_mode.zig:22  pub const Span`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub rows: usize,
    pub skip: usize,
    pub slot: u32,
}

impl Span {
    /// The pass's row holding the sequence's row r (r at least `skip`).
    ///
    /// Upstream: `train_mode.zig:30  pub fn row`.
    pub fn row(&self, r: usize) -> usize {
        self.at + r - self.skip
    }
}

/// A sequence's rows that predict its answer: the first in the pass, where
/// they sit among the head's rows, how many.
///
/// Upstream: `train_mode.zig:34  pub const Answer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Answer {
    pub first: usize,
    pub at: usize,
    pub rows: usize,
}

/// Each sequence's answer rows, packed for the head (no other row's loss or
/// gradient there is anything but zero); returns the total.
///
/// Upstream: `train_mode.zig:38  pub fn answers`.
pub fn answers(seqs: &[Seq<'_>], spans: &[Span], out: &mut [Answer]) -> usize {
    let mut at = 0;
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

    /// Upstream has no walk; this one pins the reading modes, the span row
    /// and the packed answer rows.
    #[test]
    fn the_pass_modes_and_rows_are_whole() {
        assert!(reads(Mode::Project));
        assert!(reads(Mode::Prime));
        assert!(!reads(Mode::Target));
        assert!(!reads(Mode::Loss));

        let sp = Span {
            at: 10,
            rows: 4,
            skip: 2,
            slot: 0,
        };
        assert_eq!(sp.row(2), 10);
        assert_eq!(sp.row(5), 13);

        let ids = [1u32, 2, 3, 4];
        let seqs = [
            Seq {
                ids: &ids,
                start: 2,
                ..Seq::default()
            },
            Seq {
                ids: &ids,
                start: 3,
                skip: 1,
                ..Seq::default()
            },
        ];
        let spans = [
            Span {
                at: 0,
                rows: 3,
                ..Span::default()
            },
            Span {
                at: 3,
                rows: 2,
                skip: 1,
                ..Span::default()
            },
        ];
        let mut out = [Answer::default(); 2];
        assert_eq!(answers(&seqs, &spans, &mut out), 3);
        assert_eq!(out[0], Answer { first: 1, at: 0, rows: 2 });
        assert_eq!(out[1], Answer { first: 4, at: 2, rows: 1 });
        assert_eq!(Seq::default().scale, 1.0);
    }
}
