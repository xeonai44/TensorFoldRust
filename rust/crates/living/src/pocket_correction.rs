//! Contrastive outputs for a correction: fit the new answer and subtract the
//! old answer's loss gradient.
//!
//! Port of `zig/src/living/pocket_correction.zig` (39 lines).

use std::fmt;

use crate::lesson_route::Turn;
use crate::pocket::{Buffers, Key};
use crate::pocket_pack as pack;
use crate::subspace;
use crate::train_mode::{Mode, Nudge, Result as StepResult, Seq, Span};

/// The old answer's weight against the new one.
///
/// Upstream: `pocket_correction.zig:8  const weight`.
const WEIGHT: f32 = 0.5;

/// Why a correction failed.
///
/// Upstream: `pocket_correction.zig`'s error set.
#[derive(Debug)]
pub enum CorrectionError<E> {
    /// The old answer names no subject, or a neuron is not keyed on one.
    SubjectMissing,
    /// No subject neuron to correct.
    NeuronsMissing,
    /// The pass's loss or a pushed gradient was not finite.
    Nonfinite,
    /// The trainer's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for CorrectionError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CorrectionError::SubjectMissing => f.write_str("correction subject missing"),
            CorrectionError::NeuronsMissing => f.write_str("correction neurons missing"),
            CorrectionError::Nonfinite => f.write_str("nonfinite correction gradient"),
            CorrectionError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for CorrectionError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CorrectionError::Host(e) => Some(e),
            _ => None,
        }
    }
}

/// The trainer surface a correction uses.
pub trait CorrectionTrainer {
    /// The trainer's refusal.
    type Error;

    /// One pass over `seqs`.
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

    /// The pass spans.
    fn spans(&self) -> &[Span];

    /// The gradient at nudge row `i`, key `key`, layer `layer`, to clear.
    fn delta_at(&mut self, i: usize, key: usize, layer: usize) -> &mut [f32];

    /// The gradient at nudge row `i`, key `key`, layer `layer`.
    fn push_at(&self, i: usize, key: usize, layer: usize) -> &[f32];

    /// Layer `layer`'s normalized row.
    fn normed(&mut self, layer: usize, row: usize) -> &[u16];
}

/// One old answer each step, rotating through the training questions; only
/// the new subject neurons receive its push.
///
/// Upstream: `pocket_correction.zig:11  pub fn add`.
///
/// # Errors
/// A missing subject or neurons, a non-finite loss or gradient, or the
/// trainer's refusal.
pub fn add<T: CorrectionTrainer>(
    p: &mut Buffers,
    t: &mut T,
    family: &crate::family::Family,
    grad: &mut [f32],
    positive: usize,
) -> Result<(), CorrectionError<T::Error>> {
    if p.against.is_empty() {
        return Ok(());
    }
    let at = p.values.round % p.against.len();
    let ex = p.against[at].clone();
    let ex = ex.as_example();
    let row = crate::pocket::subject_row(&ex).ok_or(CorrectionError::SubjectMissing)?;
    let mut mask: u64 = 0;
    for x in &p.taken {
        if x.key != Key::Subject {
            return Err(CorrectionError::SubjectMissing);
        }
        let l = p.moe[x.slot];
        mask |= 1u64 << l;
        t.delta_at(0, 1, l).fill(0.0);
    }
    if mask == 0 {
        return Err(CorrectionError::NeuronsMissing);
    }
    let sq = Seq {
        ids: ex.ids,
        start: ex.start as usize,
        decide: ex.decide as usize,
        nudge: Nudge {
            layers: [0, mask, 0],
            rows: [0, row, 0],
        },
        ..Seq::default()
    };
    let mut result = [StepResult::default(); 1];
    t.pass(&[sq], Mode::Target, pack::TURN, &mut result)
        .map_err(CorrectionError::Host)?;
    if !result[0].loss.is_finite() {
        return Err(CorrectionError::Nonfinite);
    }
    let d = p.hidden;
    for (j, x) in p.taken.iter().enumerate() {
        let l = p.moe[x.slot];
        let at = t.spans()[0].row(row);
        let activation = p.act(x.slot, x.neuron, t.normed(l, at), family);
        let push = t.push_at(0, 1, l);
        if push.iter().any(|v| !v.is_finite()) {
            return Err(CorrectionError::Nonfinite);
        }
        subtract(&mut grad[j * d..][..d], positive as f32 * activation, push);
    }
    Ok(())
}

/// Negative old-answer gradient, alongside the existing positive new-answer
/// gradient in the same output solve.
///
/// Upstream: `pocket_correction.zig:36  pub fn subtract`.
pub fn subtract(grad: &mut [f32], activation: f32, push: &[f32]) {
    subspace::axpy(grad, -WEIGHT * activation, push);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lesson_examples::Owned;
    use crate::pocket::{Key, Taken};

    struct Fake {
        spans: Vec<Span>,
        delta: Vec<f32>,
        push: Vec<f32>,
        normed: Vec<u16>,
        passed: usize,
    }

    impl CorrectionTrainer for Fake {
        type Error = ();

        fn pass(
            &mut self,
            _seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: Turn,
            out: &mut [StepResult],
        ) -> Result<(), ()> {
            self.passed += 1;
            out[0] = StepResult {
                loss: 1.0,
                recalled: false,
            };
            Ok(())
        }

        fn spans(&self) -> &[Span] {
            &self.spans
        }

        fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
            &mut self.delta
        }

        fn push_at(&self, _i: usize, _key: usize, _layer: usize) -> &[f32] {
            &self.push
        }

        fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
            &self.normed[row * 2..][..2]
        }
    }

    /// Upstream has no walk; this one pins the mask, the pass and the
    /// subtracted gradient.
    #[test]
    fn the_old_answers_gradient_is_subtracted() {
        let ids = [0u32, 1, 2, 3, 4, 5];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            ..crate::lesson_examples::Example::default()
        };
        let mut p = Buffers::new(2, 1, 1);
        p.moe.push(0);
        p.against.push(Owned::from(&ex));
        p.taken.push(Taken {
            slot: 0,
            neuron: 0,
            key: Key::Subject,
        });
        p.up[..2].copy_from_slice(&[1.0, 0.0]);
        let mut t = Fake {
            spans: vec![Span {
                at: 0,
                rows: 6,
                ..Span::default()
            }],
            delta: vec![0.0, 0.0],
            push: vec![1.0, 2.0],
            normed: vec![0u16; 12],
            passed: 0,
        };
        t.normed[2 * 2] = 0x3f80; // bf16 1.0 at the subject row's first input
        let mut grad = [0f32; 2];
        add(&mut p, &mut t, &crate::families::NEMOTRON_H, &mut grad, 2).expect("corrected");
        assert_eq!(t.passed, 1);
        // act = relu(1)^2 = 1; grad -= 0.5 * (2 * 1) * push
        assert_eq!(grad, [-1.0, -2.0]);

        let mut none = [0f32; 2];
        subtract(&mut none, 2.0, &[1.0, 1.0]);
        assert_eq!(none, [-1.0, -1.0]);
    }
}
