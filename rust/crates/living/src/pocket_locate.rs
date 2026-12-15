//! Causal placement: remove one key row's layer contribution, rank the
//! answer-logit drops, then bound the budget.
//!
//! Partial port of `zig/src/living/pocket_locate.zig` (118 lines): the
//! selection and its state. `logit`, `answers` and `once` read the owner and
//! the trainer and follow with them.

use std::fmt;

use crate::lesson_examples::Example;
use crate::lesson_examples::Owned;
use crate::pocket::Buffers;
use crate::train_mode::{Mode, Result as StepResult, Seq};
use crate::trainer::Trainer;

/// At least this many layers are kept.
///
/// Upstream: `pocket_locate.zig:6  pub const floor`.
pub const FLOOR: usize = 2;

/// And at most this many.
///
/// Upstream: `pocket_locate.zig:7  pub const ceiling`.
pub const CEILING: usize = 10;

/// Answer rows read for the ranking.
///
/// Upstream: `pocket_locate.zig:8  pub const questions`.
pub const QUESTIONS: usize = 8;

const MAX_SLOTS: usize = 64;

/// Why a placement failed.
///
/// Upstream: `pocket_locate.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocateError {
    /// A score was not finite.
    NonfiniteCausalLogit,
    /// Fewer than [`FLOOR`] layers are free.
    PocketFull,
    /// The probe asked for an answer row.
    BadCausalProbe,
    /// No answer rows were given.
    NoCausalQuestions,
    /// More layers than slots.
    TooManyCausalLayers,
}

impl fmt::Display for LocateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LocateError::NonfiniteCausalLogit => f.write_str("nonfinite causal logit"),
            LocateError::PocketFull => f.write_str("pocket full"),
            LocateError::BadCausalProbe => f.write_str("bad causal probe"),
            LocateError::NoCausalQuestions => f.write_str("no causal questions"),
            LocateError::TooManyCausalLayers => f.write_str("too many causal layers"),
        }
    }
}

impl std::error::Error for LocateError {}

/// Which layer and row a diagnostic forward is probing.
///
/// Upstream: `pocket_locate.zig:12  pub const Probe`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
    pub active: bool,
    pub layer: Option<usize>,
    pub row: usize,
}

/// The placement's progress over a lesson.
///
/// Upstream: `pocket_locate.zig:13  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub enabled: bool,
    pub done: bool,
    pub example: usize,
    pub slot: usize,
    pub baseline: Option<f32>,
    pub score: [f32; MAX_SLOTS],
    pub chosen: [bool; MAX_SLOTS],
}

impl Default for State {
    fn default() -> State {
        State {
            enabled: false,
            done: false,
            example: 0,
            slot: 0,
            baseline: None,
            score: [0.0; MAX_SLOTS],
            chosen: [false; MAX_SLOTS],
        }
    }
}

/// Why a placement pass failed.
///
/// Upstream: `pocket_locate.zig`'s error set.
#[derive(Debug)]
pub enum LocatePassError<E> {
    /// A named placement error.
    Locate(LocateError),
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for LocatePassError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LocatePassError::Locate(e) => write!(f, "{e}"),
            LocatePassError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for LocatePassError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LocatePassError::Locate(e) => Some(e),
            LocatePassError::Trainer(e) => Some(e),
        }
    }
}

/// Raw correct-answer logits, averaged over its tokens, by one diagnostic
/// forward with the probe set.
///
/// Upstream: `pocket_locate.zig:21  pub fn logit`.
///
/// # Errors
/// A probe already active or on an answer row, or the trainer's refusal.
pub fn logit<T: Trainer>(
    t: &mut T,
    ex: &Example<'_>,
    layer: Option<usize>,
    row: usize,
) -> Result<f32, LocatePassError<T::Error>> {
    if t.probe().active || row >= ex.start as usize {
        return Err(LocatePassError::Locate(LocateError::BadCausalProbe));
    }
    *t.probe() = Probe {
        active: true,
        layer,
        row,
    };
    let seq = Seq {
        ids: ex.ids,
        start: ex.start as usize,
        decide: ex.decide as usize,
        ..Seq::default()
    };
    let mut out = [StepResult::default(); 1];
    let result = t.pass(&[seq], Mode::Loss, crate::pocket_pack::TURN, &mut out);
    *t.probe() = Probe::default();
    result.map_err(LocatePassError::Trainer)?;
    if !out[0].loss.is_finite() {
        return Err(LocatePassError::Locate(LocateError::NonfiniteCausalLogit));
    }
    Ok(-out[0].loss)
}

/// A correction locates its existing belief; a new fact locates its
/// requested answer.
///
/// Upstream: `pocket_locate.zig:65  pub fn answers`.
pub fn answers(p: &Buffers) -> &[Owned] {
    if !p.against.is_empty() {
        &p.against
    } else {
        &p.answered
    }
}

/// Largest positive drops first, at least two and at most ten layers; ties
/// keep the earlier layer.
///
/// Upstream: `pocket_locate.zig:31  pub fn select`.
///
/// # Errors
/// A non-finite score, or fewer than [`FLOOR`] free layers.
pub fn select(scores: &[f32], free: &[bool], chosen: &mut [bool]) -> Result<usize, LocateError> {
    chosen.fill(false);
    let mut peak: f32 = 0.0;
    let mut available = 0;
    for (x, f) in scores.iter().zip(free) {
        if !x.is_finite() {
            return Err(LocateError::NonfiniteCausalLogit);
        }
        if *f {
            available += 1;
            peak = peak.max(*x);
        }
    }
    if available < FLOOR {
        return Err(LocateError::PocketFull);
    }
    let mut n = 0;
    while n < CEILING.min(available) {
        let mut best: Option<usize> = None;
        for i in 0..scores.len() {
            if !free[i] || chosen[i] {
                continue;
            }
            match best {
                Some(b) if scores[i] <= scores[b] => {}
                _ => best = Some(i),
            }
        }
        let i = best.expect("an available row");
        if n >= FLOOR && (scores[i] <= 0.0 || scores[i] < peak * 0.1) {
            break;
        }
        chosen[i] = true;
        n += 1;
    }
    Ok(n)
}

/// One forward per unit, on up to eight lesson answers; no held-out answer
/// enters the causal ranking; true once the placement is done.
///
/// Upstream: `pocket_locate.zig:74  pub fn once`.
///
/// # Errors
/// Too many layers, no questions, a non-finite logit, or the trainer's
/// refusal.
pub fn once<T: Trainer>(
    p: &mut Buffers,
    t: &mut T,
) -> Result<bool, LocatePassError<T::Error>> {
    if !p.locate.enabled || p.locate.done {
        return Ok(true);
    }
    let n = p.moe.len();
    if n > MAX_SLOTS {
        return Err(LocatePassError::Locate(LocateError::TooManyCausalLayers));
    }
    let source_len = answers(p).len();
    if p.locate.example < QUESTIONS.min(source_len) {
        let ex = answers(p)[p.locate.example].clone();
        let ex = ex.as_example();
        let row = crate::pocket::subject_row(&ex).unwrap_or(ex.decide as usize);
        if p.locate.baseline.is_none() {
            let base = t
                .causal_logit(&ex, None, row)
                .map_err(LocatePassError::Trainer)?;
            p.locate.baseline = Some(base);
            return Ok(false);
        }
        if p.locate.slot < n {
            let j = p.locate.slot;
            p.locate.slot += 1;
            if p.used[j] < p.neurons {
                let altered = t
                    .causal_logit(&ex, Some(p.moe[j]), row)
                    .map_err(LocatePassError::Trainer)?;
                p.locate.score[j] +=
                    (p.locate.baseline.expect("a baseline") - altered).max(0.0);
            }
            return Ok(false);
        }
        p.locate.example += 1;
        p.locate.slot = 0;
        p.locate.baseline = None;
        return Ok(false);
    }
    if p.locate.example == 0 {
        return Err(LocatePassError::Locate(LocateError::NoCausalQuestions));
    }
    let mut free = [false; MAX_SLOTS];
    for (i, used) in p.used.iter().enumerate() {
        free[i] = *used < p.neurons;
        p.locate.score[i] /= p.locate.example as f32;
    }
    let count = select(
        &p.locate.score[..n],
        &free[..n],
        &mut p.locate.chosen[..n],
    )
    .map_err(LocatePassError::Locate)?;
    // Preserve the requested key shares, putting rounding's remainder on the
    // largest share.
    let original = p.split;
    let total = original[0] + original[1] + original[2];
    let mut largest: usize = 0;
    let mut assigned: usize = 0;
    for (k, x) in original.iter().enumerate() {
        if *x > original[largest] {
            largest = k;
        }
        p.split[k] = count * x / total;
        assigned += p.split[k];
    }
    p.split[largest] += count - assigned;
    for (j, layer) in p.moe.iter().enumerate() {
        eprintln!(
            "slide locate: layer {layer}, mean answer-logit drop {:.6}, selected {}",
            p.locate.score[j], p.locate.chosen[j]
        );
    }
    eprintln!(
        "slide locate: {count} layers from {} questions (floor {FLOOR}, ceiling {CEILING})",
        p.locate.example
    );
    p.locate.done = true;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocket::Key;
    use crate::pocket_pack as pack;

    /// Upstream: `pocket_locate_test.zig:63  test "causal placement: floor,
    /// ceiling, full pockets, nonfinite reads and failure cleanup"` (the
    /// selection half; the probe-half needs the owner).
    #[test]
    fn the_selection_keeps_its_bounds() {
        let mut scores = [1f32; 16];
        let mut free = [true; 16];
        let mut chosen = [false; 16];
        assert_eq!(select(&scores, &free, &mut chosen), Ok(CEILING));
        scores.fill(0.0);
        assert_eq!(select(&scores, &free, &mut chosen), Ok(FLOOR));
        free[0] = false;
        select(&scores, &free, &mut chosen).expect("a selection");
        assert!(!chosen[0]);
        free.fill(false);
        assert_eq!(select(&scores, &free, &mut chosen), Err(LocateError::PocketFull));
        scores[0] = f32::NAN;
        assert_eq!(
            select(&scores, &free, &mut chosen),
            Err(LocateError::NonfiniteCausalLogit)
        );
    }
    #[derive(Default)]
    struct Fake {
        probe: Probe,
        calls: usize,
        fail: bool,
    }

    impl pack::PackedTrainer for Fake {
        type Error = ();

        fn packs(&self) -> bool {
            true
        }

        fn span_count(&self) -> usize {
            1
        }

        fn pack(&self) -> usize {
            64
        }

        fn pass(
            &mut self,
            seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: crate::lesson_route::Turn,
            out: &mut [StepResult],
        ) -> Result<(), ()> {
            self.calls += 1;
            if self.fail {
                return Err(());
            }
            // a tiny residual model: only two layers at the subject row carry
            // the answer, and every layer's second coordinate grows by a huge
            // unrelated amount, so activation-norm ranking fails
            let mut residual = [[0f32; 2]; 4];
            for l in 0..8 {
                let before = residual;
                for r in residual.iter_mut() {
                    r[1] += 1000.0;
                }
                residual[1][0] += if l == 1 {
                    3.0
                } else if l == 5 {
                    5.0
                } else {
                    0.0
                };
                if self.probe.active && self.probe.layer == Some(l) {
                    residual[self.probe.row] = before[self.probe.row];
                }
            }
            let answer = residual[1][0] + seqs[0].ids[0] as f32 * 0.01;
            out[0] = StepResult {
                loss: -answer,
                recalled: false,
            };
            Ok(())
        }
    }

    impl Trainer for Fake {
        fn normed(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn pass_spans(&self) -> &[crate::train_mode::Span] {
            &[]
        }

        fn prefixes_most(&self) -> usize {
            0
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }

        fn tap_rows(
            &mut self,
            _ids: &[u32],
            _context: usize,
            _want: &[u32],
            _moe: &[usize],
            _out: &mut [u16],
        ) -> Result<(), ()> {
            Ok(())
        }

        fn probe(&mut self) -> &mut Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            ex: &Example<'_>,
            layer: Option<usize>,
            row: usize,
        ) -> Result<f32, ()> {
            logit(self, ex, layer, row).map_err(|_| ())
        }
    
        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config::default()
        }

        fn set_nudge(&mut self, _nudge: crate::train_mode::Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut []
        }

        fn push(&self) -> &[f32] {
            &[]
        }

        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: crate::train_mode::Mode,
            _turn: crate::lesson_route::Turn,
        ) -> Result<crate::train_mode::Result, ()> {
            Ok(crate::train_mode::Result::default())
        }

        fn residual(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn key(&self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn sites_first(&self) -> usize {
            0
        }

        fn sites_cap(&self) -> usize {
            1
        }

        fn site(&mut self, _layer: usize) -> crate::editor::Site<'_> {
            crate::editor::Site {
                a: &mut [],
                b: &mut [],
                in_dim: 0,
                out_dim: 0,
            }
        }

        fn attach(&mut self) {}

        fn sites_needs(&self) -> &[f32] {
            &[]
        }

        fn set_site_need(&mut self, _block: usize, _value: f32) {}

        fn sites_close(&mut self) {}

        fn sites_rank(&self) -> usize {
            0
        }

        fn sites_restore(&mut self) {}

        fn sites_keep(&mut self) {}

        fn sites_open(&mut self, _coef: &[f32]) -> Result<(), ()> {
            Ok(())
        }

        fn score(&self) -> &[f32] {
            &[]
        }

        fn projected(&self, _layer: usize, _row: usize) -> &[f32] {
            &[]
        }

        fn sites_frame(&mut self) {}

        fn sites_aim(&mut self, _layer: usize, _dir: &[f32], _weight: f32, _mean: f32) {}

        fn sites_clear(&mut self) {}

        fn set_sketched(&mut self, _rows: usize) {}
}

    /// Upstream: `pocket_locate_test.zig:20  test "causal placement: known
    /// answer layers survive huge unrelated activations and use the subject
    /// row"`.
    #[test]
    fn known_answer_layers_survive_huge_unrelated_activations() {
        let ids = [7u32, 11, 3, 4, 5];
        let ex = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 1,
            ..Example::default()
        };
        let mut p = Buffers::new(2, crate::families::NEMOTRON_H.neurons, 8);
        p.mode = crate::pocket::Mode::Subject;
        p.locate.enabled = true;
        p.answered.push(Owned::from(&ex));
        p.split = [0, 10, 0];
        p.moe = (0..8).collect();
        p.used = vec![0; 8];
        let mut m = Fake::default();
        while !once(&mut p, &mut m).expect("a pass") {}
        assert_eq!(p.split, [0, 2, 0]);
        for l in 0..8 {
            assert_eq!(l == 1 || l == 5, p.candidate(l, l, Key::Subject));
            let want = if l == 1 {
                3.0
            } else if l == 5 {
                5.0
            } else {
                0.0
            };
            assert!((p.locate.score[l] - want).abs() < 1e-5, "layer {l}");
        }
        assert_eq!(m.calls, 9);
        assert!(!m.probe.active);
        let base = m.causal_logit(&ex, None, 1).expect("base");
        assert_eq!(base, m.causal_logit(&ex, Some(5), 2).expect("same"));
        assert!(m.causal_logit(&ex, Some(5), 1).expect("less") < base);
    }

    /// Upstream: `pocket_locate_test.zig:84  test "causal placement:
    /// comparison mode retains the old middle-layer candidates"`.
    #[test]
    fn comparison_mode_retains_the_old_middle_layer_candidates() {
        let mut p = Buffers::new(2, crate::families::NEMOTRON_H.neurons, 0);
        p.mode = crate::pocket::Mode::Subject;
        p.layers = 40;
        for l in 0..40 {
            assert_eq!((8..=25).contains(&l), p.candidate(l, l, Key::Subject), "layer {l}");
        }
        let mut m = Fake::default();
        assert!(once(&mut p, &mut m).expect("nothing to place"));
        assert_eq!(m.calls, 0);
    }

    /// Upstream: `pocket_locate_test.zig:20  test "causal placement: known
    /// answer layers survive huge unrelated activations and use the subject
    /// row"` needs the owner's `candidate`; this one drives the placement pass.
    #[test]
    fn the_placement_pass_scores_and_resplits() {
        let ids = [0u32, 1, 2, 3];
        let ex = Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            ..Example::default()
        };
        let mut p = Buffers::new(2, 64, 2);
        p.moe = vec![0, 1];
        p.used = vec![0, 0];
        p.locate.enabled = true;
        p.split = [0, 10, 0];
        p.answered.push(Owned::from(&ex));
        p.answered.push(Owned::from(&ex));
        let mut t = Fake::default();
        let mut done = false;
        let mut steps = 0;
        while !done && steps < 100 {
            done = once(&mut p, &mut t).expect("a pass");
            steps += 1;
        }
        assert!(done);
        assert!(p.locate.done);
        assert_eq!(p.split, [0, 2, 0]);
        assert_eq!(t.calls, 6);
        assert!(p.locate.score[0] >= 0.0 && p.locate.score[1] > 0.0);
    }
}
