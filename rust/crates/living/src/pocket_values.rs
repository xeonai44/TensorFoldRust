//! A fact's pocket outputs fitted by Adam through the real forward until
//! held-out loss stops falling, then judged.
//!
//! Partial port of `zig/src/living/pocket_values.zig` (441 lines): the
//! fitting state and its draws. `value_once`, `judge_once` and `absorb` read
//! the owner and the trainer and follow with them.

use crate::pocket_prefix::Prefixes;
use crate::train_mode::Seq;

/// Adam steps fitting the fact's neurons' outputs, a round at most.
///
/// Upstream: `pocket_values.zig:15  const value_steps`.
pub const VALUE_STEPS: usize = 60;

/// And at least.
///
/// Upstream: `pocket_values.zig:16  const min_value_steps`.
pub const MIN_VALUE_STEPS: usize = 12;

/// The fact's answers a step takes, drawn in shuffled passes.
///
/// Upstream: `pocket_values.zig:17  const batch`.
pub const BATCH: usize = 8;

/// As many other prompts' answers its subject neurons fire on, which are to
/// stay as they were.
///
/// Upstream: `pocket_values.zig:18  const keep_batch`.
pub const KEEP_BATCH: usize = 8;

/// Earlier facts' answers on its subject, when their outputs are fitted with
/// its.
///
/// Upstream: `pocket_values.zig:19  const joint_batch`.
pub const JOINT_BATCH: usize = 8;

/// Steps between readings of the held-out answers' loss.
///
/// Upstream: `pocket_values.zig:20  const judge_every`.
pub const JUDGE_EVERY: usize = 4;

/// Readings without a better held-out loss after which the outputs stop, the
/// best kept.
///
/// Upstream: `pocket_values.zig:21  const patience`.
pub const PATIENCE: usize = 3;

/// A step's size against the residual's.
///
/// Upstream: `pocket_values.zig:22  const reach`.
pub const REACH: f32 = 0.1;

/// The outputs' squared size against the residual's, added to the loss.
///
/// Upstream: `pocket_values.zig:23  const decay`.
pub const DECAY: f32 = 0.05;

/// An answer's outputs scaled down to as little as this while fitting: new
/// wordings fire less.
///
/// Upstream: `pocket_values.zig:24  const weakest`.
pub const WEAKEST: f32 = 0.5;

/// The outputs' fitting as it goes: its Adam state and the held-out readings.
///
/// Upstream: `pocket_values.zig:27  pub const State`.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub round: usize,
    /// The step's fact answers' summed loss.
    pub loss: f32,
    /// And that of its answers that are to stay.
    pub kept: f32,
    pub first_loss: f32,
    /// The fact answers' loss over recent steps.
    pub running: f32,
    pub keep_running: f32,
    /// Reading the held-out answers' loss with the outputs as they are.
    pub judging: bool,
    pub held_loss: f32,
    /// The lowest held-out loss read this round, and the outputs it came
    /// with.
    pub best_held: f32,
    pub best_step: usize,
    /// Readings since it last fell.
    pub stale: usize,
    pub best: Vec<f32>,
    /// The fact's answers in this pass's shuffled order.
    pub order: Vec<usize>,
    pub drawn: usize,
    /// The answers that are to stay, likewise.
    pub keep_order: Vec<usize>,
    pub keep_drawn: usize,
    /// Each answer to stay, its loss when last drawn (-1: not yet).
    pub keep_loss: Vec<f32>,
    /// The earlier facts' answers fitted with it, likewise.
    pub joint_order: Vec<usize>,
    pub joint_drawn: usize,
    /// The step's earlier facts' answers' summed loss.
    pub joint: f32,
    pub joint_running: f32,
    pub shuffles: u64,
    /// [4, taken, D]: the outputs, Adam's two moments, a step's gradient.
    pub adam: Vec<f32>,
    /// [taken]: the residual's length after each neuron's layer, at its row.
    pub size: Vec<f32>,
    /// Answers drawn this round that fired no neuron, or whose loss or
    /// gradient was not finite.
    pub idle: usize,
    /// The answers' rows no output reaches, run once.
    pub prefixes: Prefixes,
}

impl Default for State {
    fn default() -> State {
        State {
            round: 0,
            loss: 0.0,
            kept: 0.0,
            first_loss: 0.0,
            running: 0.0,
            keep_running: 0.0,
            judging: false,
            held_loss: 0.0,
            best_held: f32::INFINITY,
            best_step: 0,
            stale: 0,
            best: Vec::new(),
            order: Vec::new(),
            drawn: 0,
            keep_order: Vec::new(),
            keep_drawn: 0,
            keep_loss: Vec::new(),
            joint_order: Vec::new(),
            joint_drawn: 0,
            joint: 0.0,
            joint_running: 0.0,
            shuffles: 0,
            adam: Vec::new(),
            size: Vec::new(),
            idle: 0,
            prefixes: Prefixes::default(),
        }
    }
}

impl State {
    /// A round begun: the readings cleared; the outputs and Adam's moments as
    /// they are.
    ///
    /// Upstream: `pocket_values.zig:59  pub fn restart`.
    pub fn restart(&mut self) {
        self.round = 0;
        self.idle = 0;
        self.loss = 0.0;
        self.kept = 0.0;
        self.judging = false;
        self.held_loss = 0.0;
        self.best_held = f32::INFINITY;
        self.best_step = 0;
        self.stale = 0;
    }

    /// A fact's `taken` neurons begun on its `answers` (its own and those to
    /// stay): outputs zero, passes drawn afresh.
    ///
    /// Upstream: `pocket_values.zig:76  pub fn begin`.
    pub fn begin(&mut self, taken: usize, d: usize, answers: usize) {
        self.prefixes.begin(answers);
        self.adam.clear();
        self.adam.resize(4 * taken * d, 0.0);
        self.size.clear();
        self.size.resize(taken, 0.0);
        self.order.clear();
        self.drawn = 0;
        self.keep_order.clear();
        self.keep_drawn = 0;
        self.keep_loss.clear();
        self.joint_order.clear();
        self.joint_drawn = 0;
        // a fit that never reads a better held-out loss keeps its own
        // outputs, not the last fact's
        self.best.clear();
    }
}

/// The next of `n` (more than none) in shuffled passes, a new order each
/// pass. The shuffle is a deterministic stand-in for Zig's seeded PRNG.
///
/// Upstream: `pocket_values.zig:94  fn draw`. Public until the step that
/// calls it lands.
pub fn draw(order: &mut Vec<usize>, drawn: &mut usize, shuffles: &mut u64, n: usize) -> usize {
    if *drawn == order.len() {
        order.clear();
        order.extend(0..n);
        *shuffles += 1;
        let mut x = *shuffles;
        for i in (1..order.len()).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            order.swap(i, (x as usize) % (i + 1));
        }
        *drawn = 0;
    }
    *drawn += 1;
    order[*drawn - 1]
}

/// An answer an output step drew: the fact's own or one that is to stay,
/// which (own answers first), its sequence.
///
/// Upstream: `pocket_values.zig:123  const Drawn`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawn<'a> {
    pub own: bool,
    pub joint: bool,
    pub which: usize,
    pub seq: Seq<'a>,
}

/// The answer to stay that read worst when last drawn and is not in this
/// step yet, or none (none read above zero).
///
/// Upstream: `pocket_values.zig:113  fn worstKeep`.
pub fn worst_keep(s: &State, step: &[Drawn<'_>], own: usize) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (e, loss) in s.keep_loss.iter().enumerate() {
        if *loss <= 0.0 || (best.is_some() && *loss <= s.keep_loss[best.expect("a best")]) {
            continue;
        }
        if !step
            .iter()
            .any(|dr| !dr.own && dr.which == own + e)
        {
            best = Some(e);
        }
    }
    best
}

/// A unit value from a round and a draw index, in [0, 1).
///
/// Upstream: `pocket_values.zig:304  fn unit`.
pub fn unit(round: usize, at: usize) -> f32 {
    let mut x: u64 = ((round as u64) << 32) ^ at as u64;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the pass shuffle, the begin reset
    /// and the worst-keep choice.
    #[test]
    fn draws_shuffle_in_passes_and_keep_the_worst() {
        let mut order = Vec::new();
        let mut drawn = 0;
        let mut shuffles = 0;
        let mut seen = Vec::new();
        for _ in 0..5 {
            seen.push(draw(&mut order, &mut drawn, &mut shuffles, 5));
        }
        let mut sorted = seen.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, [0, 1, 2, 3, 4]);
        assert_eq!(shuffles, 1);

        let mut s = State::default();
        s.begin(3, 4, 2);
        assert_eq!(s.adam.len(), 4 * 3 * 4);
        assert_eq!(s.size, [0.0; 3]);
        assert_eq!(s.prefixes.list.len(), 2);
        s.restart();
        assert_eq!(s.best_held, f32::INFINITY);

        let s = State {
            keep_loss: vec![-1.0, 0.7, 0.2, 0.9],
            ..State::default()
        };
        let seq = Seq::default();
        let step = [Drawn {
            own: false,
            joint: false,
            which: 10 + 3,
            seq,
        }];
        assert_eq!(worst_keep(&s, &step, 10), Some(1));
        assert_eq!(worst_keep(&s, &[], 10), Some(3));
        for u in [unit(0, 0), unit(1, 2), unit(7, 7)] {
            assert!((0.0..1.0).contains(&u));
        }
        assert_ne!(unit(0, 0), unit(0, 1));
    }
}
