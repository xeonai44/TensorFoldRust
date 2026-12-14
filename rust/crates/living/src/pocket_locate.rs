//! Causal placement: remove one key row's layer contribution, rank the
//! answer-logit drops, then bound the budget.
//!
//! Partial port of `zig/src/living/pocket_locate.zig` (118 lines): the
//! selection and its state. `logit`, `answers` and `once` read the owner and
//! the trainer and follow with them.

use std::fmt;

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

/// A correction locates its existing belief; a new fact locates its
/// requested answer.
///
/// Upstream: `pocket_locate.zig:65  pub fn answers`.
pub fn answers(p: &crate::pocket::Buffers) -> &[crate::lesson_examples::Owned] {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
