//! The pocket's passes with their sequences side by side: as many as one
//! pass of the trainer holds, run together.
//!
//! Port of `zig/src/living/pocket_pack.zig` (42 lines).

use crate::lesson_examples::Example;
use crate::lesson_route::{self, Turn};
use crate::train_mode::{Mode, Result as StepResult, Seq};

/// The trainer surface a packed pass reads.
pub trait PackedTrainer {
    /// A pass's failure.
    type Error;

    /// Whether a pass holds several sequences.
    fn packs(&self) -> bool;

    /// How many sequences a pass can hold.
    fn span_count(&self) -> usize;

    /// The rows a pass holds.
    fn pack(&self) -> usize;

    /// Runs one pass over `seqs`, writing one result each.
    ///
    /// # Errors
    /// The trainer's refusal.
    fn pass(
        &mut self,
        seqs: &[Seq<'_>],
        mode: Mode,
        turn: Turn,
        out: &mut [StepResult],
    ) -> Result<(), Self::Error>;
}

/// How many of `seqs`, from the first, one pass of trainer t holds: as many
/// as fit, at least one.
///
/// Upstream: `pocket_pack.zig:10  pub fn fits`.
pub fn fits<T: PackedTrainer>(t: &T, seqs: &[Seq<'_>]) -> usize {
    if !t.packs() {
        return seqs.len().min(1);
    }
    let mut rows = 0;
    let mut n = 0;
    while n < seqs.len() && n < t.span_count() {
        rows += seqs[n].ids.len() - 1 - seqs[n].skip;
        if rows > t.pack() && n > 0 {
            break;
        }
        n += 1;
    }
    n
}

/// The sequence an example makes, its pocket unscaled and nothing nudged.
///
/// Upstream: `pocket_pack.zig:20  pub fn seq`.
pub fn seq<'a>(ex: &Example<'a>) -> Seq<'a> {
    Seq {
        ids: ex.ids,
        start: ex.start as usize,
        decide: ex.decide as usize,
        ..Seq::default()
    }
}

/// The turn every pocket pass takes: lessons of the model itself, no router
/// deciding.
///
/// Upstream: `pocket_pack.zig:25  pub const turn`.
pub const TURN: Turn = Turn {
    decide: 0,
    bits: lesson_route::Acting::EMPTY,
    whole: true,
};

/// Each of `xs` read in `mode` in as few passes as hold them, each one's
/// result into `out`.
///
/// Upstream: `pocket_pack.zig:28  pub fn read`.
pub fn read<T: PackedTrainer>(
    t: &mut T,
    xs: &[Example<'_>],
    mode: Mode,
    out: &mut [StepResult],
) -> Result<(), T::Error> {
    let seqs: Vec<Seq<'_>> = xs.iter().map(seq).collect();
    let mut at = 0;
    while at < seqs.len() {
        let n = fits(t, &seqs[at..]);
        t.pass(&seqs[at..][..n], mode, TURN, &mut out[at..][..n])?;
        at += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recorder {
        passes: Vec<usize>,
    }

    impl PackedTrainer for Recorder {
        type Error = ();

        fn packs(&self) -> bool {
            true
        }

        fn span_count(&self) -> usize {
            4
        }

        fn pack(&self) -> usize {
            5
        }

        fn pass(
            &mut self,
            seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: Turn,
            out: &mut [StepResult],
        ) -> Result<(), ()> {
            self.passes.push(seqs.len());
            for o in out {
                *o = StepResult::default();
            }
            Ok(())
        }
    }

    /// Upstream has no walk; this one pins the packing rule and the pass loop.
    #[test]
    fn the_sequences_are_packed_as_many_as_fit() {
        let ids = [1u32, 2, 3, 4];
        let short = Seq {
            ids: &ids,
            start: 1,
            ..Seq::default()
        };
        let t = Recorder::default();
        assert_eq!(fits(&t, &[short, short, short, short]), 1); // 3 rows each, 5 a pass
        assert_eq!(fits(&t, &[]), 0);

        struct One;
        impl PackedTrainer for One {
            type Error = ();
            fn packs(&self) -> bool {
                false
            }
            fn span_count(&self) -> usize {
                4
            }
            fn pack(&self) -> usize {
                5
            }
            fn pass(
                &mut self,
                _: &[Seq<'_>],
                _: Mode,
                _: Turn,
                _: &mut [StepResult],
            ) -> Result<(), ()> {
                Ok(())
            }
        }
        assert_eq!(fits(&One, &[short, short]), 1);

        let ex = Example {
            ids: &ids,
            start: 1,
            decide: 2,
            ..Example::default()
        };
        assert_eq!(seq(&ex).scale, 1.0);
        let mut t = Recorder::default();
        let xs = [ex; 3];
        let mut out = [StepResult::default(); 3];
        read(&mut t, &xs, Mode::Loss, &mut out).expect("read");
        assert_eq!(t.passes, [1, 1, 1]);
        assert_eq!(TURN.decide, 0);
        assert_eq!(TURN.bits, lesson_route::Acting::EMPTY);
    }
}
