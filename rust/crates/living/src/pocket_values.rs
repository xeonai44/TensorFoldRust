//! A fact's pocket outputs fitted by Adam through the real forward until
//! held-out loss stops falling, then judged.
//!
//! Partial port of `zig/src/living/pocket_values.zig` (441 lines): the
//! fitting state and its draws. `value_once`, `judge_once` and `absorb` read
//! the owner and the trainer and follow with them.

use std::fmt;

use crate::family::Family;
use crate::lesson_examples::Example;
use crate::lesson_route::Turn;
use crate::pocket::{Buffers, Key, Phase, PocketHost};
use crate::pocket_correction::{self, CorrectionTrainer};
use crate::pocket_fit::{dot_bf16, norm_bf16};
use crate::pocket_pack::{self as pack, PackedTrainer};
use crate::pocket_prefix::{self as prefix, Prefixes};
use crate::trainer::Trainer;
use crate::pocket_round;
use crate::subspace;
use crate::train_mode::{Mode, Nudge, Result as StepResult, Seq, Span};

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
/// which (own answers first), and the sequence it makes. The ids are owned
/// so the sequence never borrows the pocket while the pocket is updated.
///
/// Upstream: `pocket_values.zig:123  const Drawn` (it stores a `Seq`).
#[derive(Clone, Debug, PartialEq)]
pub struct Drawn {
    pub own: bool,
    pub joint: bool,
    pub which: usize,
    pub ids: Vec<u32>,
    pub start: usize,
    pub decide: usize,
    pub scale: f32,
    pub nudge: Nudge,
}

impl Drawn {
    /// The sequence this answer makes.
    pub fn seq(&self) -> Seq<'_> {
        Seq {
            ids: &self.ids,
            start: self.start,
            decide: self.decide,
            scale: self.scale,
            nudge: self.nudge,
            ..Seq::default()
        }
    }
}

/// The answer to stay that read worst when last drawn and is not in this
/// step yet, or none (none read above zero).
///
/// Upstream: `pocket_values.zig:113  fn worstKeep`.
pub fn worst_keep(s: &State, step: &[Drawn], own: usize) -> Option<usize> {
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

/// The trainer surface the values steps drive.
pub trait ValueTrainer: Trainer {
    /// The gradient at nudge row `i`, key `key`, layer `layer`.
    fn push_at(&self, i: usize, key: usize, layer: usize) -> &[f32];

    /// The same, to clear.
    fn delta_at(&mut self, i: usize, key: usize, layer: usize) -> &mut [f32];

    /// The expert's gate at a row.
    fn gate_at(&self, layer: usize, row: usize) -> f32;

    /// The first neuron row of each layer that the forward starts from.
    fn set_from(&mut self, from: &[u32]);
}

/// Why a values step failed.
///
/// Upstream: `pocket_values.zig`'s error set.
#[derive(Debug)]
pub enum ValueError<E> {
    /// No answer of the fact fires any of its neurons.
    NoKeyedAnswers,
    /// The trainer's refusal.
    Trainer(E),
    /// The host's refusal.
    Host(E),
    /// The correction step's refusal.
    Correction(pocket_correction::CorrectionError<E>),
}

impl<E: fmt::Display> fmt::Display for ValueError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueError::NoKeyedAnswers => f.write_str("no keyed answers"),
            ValueError::Trainer(e) => write!(f, "{e}"),
            ValueError::Host(e) => write!(f, "{e}"),
            ValueError::Correction(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ValueError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ValueError::Trainer(e) | ValueError::Host(e) => Some(e),
            ValueError::Correction(e) => Some(e),
            ValueError::NoKeyedAnswers => None,
        }
    }
}

impl<T: ValueTrainer> CorrectionTrainer for T {
    type Error = <T as PackedTrainer>::Error;

    fn pass(
        &mut self,
        seqs: &[Seq<'_>],
        mode: Mode,
        turn: Turn,
        out: &mut [StepResult],
    ) -> Result<(), Self::Error> {
        <T as PackedTrainer>::pass(self, seqs, mode, turn, out)
    }

    fn spans(&self) -> &[Span] {
        self.pass_spans()
    }

    fn delta_at(&mut self, i: usize, key: usize, layer: usize) -> &mut [f32] {
        <T as ValueTrainer>::delta_at(self, i, key, layer)
    }

    fn push_at(&self, i: usize, key: usize, layer: usize) -> &[f32] {
        <T as ValueTrainer>::push_at(self, i, key, layer)
    }

    fn normed(&mut self, layer: usize, row: usize) -> &[u16] {
        <T as Trainer>::normed(self, layer, row)
    }
}

/// The next of the fact's answers that any of its neurons fire on.
fn draw_keyed(p: &mut Buffers) -> Result<usize, ValueError<()>> {
    for _ in 0..2 * p.answered.len() + 1 {
        let e = draw(
            &mut p.values.order,
            &mut p.values.drawn,
            &mut p.values.shuffles,
            p.answered.len(),
        );
        if p.fires(&p.answered[e].as_example()) {
            return Ok(e);
        }
    }
    Err(ValueError::NoKeyedAnswers)
}

/// The fitted outputs into the pocket and the forward: the open fact's
/// neurons, then the earlier ones fitted with them.
fn put<T, H>(
    p: &mut Buffers,
    host: &mut H,
    family: &Family,
    vals: &[f32],
) -> Result<(), ValueError<<T as PackedTrainer>::Error>>
where
    T: ValueTrainer,
    H: PocketHost<Error = <T as PackedTrainer>::Error>,
{
    let d = p.hidden;
    let taken = p.taken.len();
    for (j, x) in p.taken.iter().enumerate() {
        let at = (x.slot * p.neurons + x.neuron) * d;
        p.down[at..][..d].copy_from_slice(&vals[j * d..][..d]);
    }
    for (j, x) in p.joint.joint.iter().enumerate() {
        let at = (x.slot * p.neurons + x.neuron) * d;
        p.down[at..][..d].copy_from_slice(&vals[(taken + j) * d..][..d]);
    }
    for j in 0..taken + p.joint.joint.len() {
        let x = if j < taken { p.taken[j] } else { p.joint.joint[j - taken] };
        let layer = p.moe[x.slot] as u32;
        p.upload(
            host,
            layer,
            x.slot,
            family.neuron.inputs() == 2,
            family.neuron.sharp,
        )
        .map_err(ValueError::Host)?;
    }
    Ok(())
}

/// One step of Adam on the outputs.
fn adam(s: &mut State, vals: &mut [f32], grad: &[f32], k: usize, d: usize, count: usize) {
    let (_, rest) = s.adam.split_at_mut(k * d);
    let (m, rest) = rest.split_at_mut(k * d);
    let (v, _) = rest.split_at_mut(k * d);
    let tt = s.round as f32;
    for j in 0..k {
        let size = s.size[j].max(1e-3);
        let lr = REACH * size / (d as f32).sqrt();
        let xs = &mut vals[j * d..][..d];
        let ms = &mut m[j * d..][..d];
        let vs = &mut v[j * d..][..d];
        let gs = &grad[j * d..][..d];
        for (((xi, mi), vi), gi) in xs.iter_mut().zip(ms).zip(vs).zip(gs) {
            let g = *gi / count.max(1) as f32 + 2.0 * DECAY * *xi / (size * size);
            *mi = 0.9 * *mi + 0.1 * g;
            *vi = 0.999 * *vi + 0.001 * g * g;
            *xi -= lr * (*mi / (1.0 - 0.9f32.powf(tt)))
                / ((*vi / (1.0 - 0.999f32.powf(tt))).sqrt() + 1e-8);
        }
    }
}

/// Answer `dr`, the pass's i-th, into the step: its loss, and each neuron's
/// push times its activation at its row.
fn absorb<T: ValueTrainer>(
    p: &mut Buffers,
    t: &mut T,
    family: &Family,
    dr: &Drawn,
    i: usize,
    got: StepResult,
    grad: &mut [f32],
) {
    let d = p.hidden;
    let masks = dr.nudge.layers;
    let rows = dr.nudge.rows;
    let sp = t.pass_spans()[i];
    // a loss or gradient that is not finite teaches nothing and would spoil
    // every step after it
    let mut bad = !got.loss.is_finite();
    for x in &p.taken {
        let key = x.key as usize;
        if masks[key] != 0 && !t.push_at(i, key, p.moe[x.slot]).iter().all(|v| v.is_finite()) {
            bad = true;
            break;
        }
    }
    if bad {
        p.values.idle += 1;
        return;
    }
    if dr.own {
        p.values.loss += got.loss;
    } else if dr.joint {
        p.values.joint += got.loss;
    } else {
        p.values.kept += got.loss;
        let at = dr.which - p.answered.len() - p.joint.joint_answers.len();
        p.values.keep_loss[at] = got.loss;
    }
    let n_taken = p.taken.len();
    for j in 0..n_taken {
        let x = p.taken[j];
        let key = x.key as usize;
        if masks[key] == 0 {
            continue;
        }
        let l = p.moe[x.slot];
        let row = sp.row(rows[key]);
        // relu(u x)^2, or a SwiGLU's silu(g x) (u x) / sharp; times its
        // expert's gate there when one scales it
        let mut a = p.act(x.slot, x.neuron, t.normed(l, row), family);
        if family.neuron.gated {
            a *= t.gate_at(l, row);
        }
        subspace::axpy(&mut grad[j * d..][..d], dr.scale * a, t.push_at(i, key, l));
        if dr.own && p.values.size[j] == 0.0 {
            p.values.size[j] = norm_bf16(t.residual(l + 1, sp.row(rows[key])));
        }
    }
    // the earlier neurons on its subject, in the forward unscaled, pushed by
    // every answer whose subject row they read
    if masks[1] != 0 {
        for jj in 0..p.joint.joint.len() {
            let x = p.joint.joint[jj];
            let j = n_taken + jj;
            let l = p.moe[x.slot];
            let z = dot_bf16(p.up_at(x.slot, x.neuron), t.normed(l, sp.row(rows[1])));
            if z <= 0.0 {
                continue;
            }
            subspace::axpy(&mut grad[j * d..][..d], z * z, t.push_at(i, 1, l));
            if p.values.size[j] == 0.0 {
                p.values.size[j] = norm_bf16(t.residual(l + 1, sp.row(rows[1])));
            }
        }
    }
}

/// One output step: its fact answers, then those that are to stay, side by
/// side; then Adam, and every few the judge; false while more remain.
///
/// Upstream: `pocket_values.zig:127  pub fn valueOnce`.
///
/// # Errors
/// No keyed answers, the trainer's refusal, the host's, or the correction's.
pub fn value_once<T, H>(
    p: &mut Buffers,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<bool, ValueError<<T as PackedTrainer>::Error>>
where
    T: ValueTrainer,
    H: PocketHost<Error = <T as PackedTrainer>::Error>,
{
    let d = p.hidden;
    let k = p.taken.len() + p.joint.joint.len();
    if p.values.judging {
        return judge_once(p, t, host, family);
    }
    if p.answered.is_empty() {
        return Err(ValueError::NoKeyedAnswers);
    }
    if p.values.round == 0 {
        let mut prefixes = std::mem::take(&mut p.values.prefixes);
        prefix::round(p, &mut prefixes);
        p.values.prefixes = prefixes;
    }
    let take = BATCH.min(p.answered.len());
    let joins = JOINT_BATCH.min(p.joint.joint_answers.len());
    let keeps = KEEP_BATCH.min(p.keeps.len());
    // the answers to stay come after both
    let kept_from = p.answered.len() + p.joint.joint_answers.len();
    let mut drawn: Vec<Drawn> = Vec::with_capacity(take + joins + keeps);
    if p.values.keep_loss.len() != p.keeps.len() {
        p.values.keep_loss.clear();
        p.values.keep_loss.resize(p.keeps.len(), -1.0);
    }
    for i in 0..take + joins + keeps {
        let own = i < take;
        let join = !own && i < take + joins;
        let ex: Example<'_>;
        let which: usize;
        let rows: [usize; 3];
        let on: [bool; 3];
        if own {
            which = draw_keyed(p).map_err(|_| ValueError::NoKeyedAnswers)?;
            ex = p.answered[which].as_example();
            let subject = crate::pocket::key_row(&ex, Key::Subject);
            let value = crate::pocket::key_row(&ex, Key::Value);
            rows = [ex.decide as usize, subject.unwrap_or(0), value.unwrap_or(0)];
            on = [true, subject.is_some(), value.is_some()];
        } else if join {
            let e = draw(
                &mut p.values.joint_order,
                &mut p.values.joint_drawn,
                &mut p.values.shuffles,
                p.joint.joint_answers.len(),
            );
            which = p.answered.len() + e;
            ex = p.joint.joint_answers[e].as_example();
            let subject = crate::pocket::key_row(&ex, Key::Subject);
            rows = [ex.decide as usize, subject.unwrap_or(0), 0];
            on = [false, subject.is_some(), false];
        } else {
            // every other one the answer that read worst (maximally
            // interfered retrieval)
            let worst = if p.worst && (i - take - joins) % 2 == 1 {
                worst_keep(&p.values, &drawn, kept_from)
            } else {
                None
            };
            let e = match worst {
                Some(e) => e,
                None => draw(
                    &mut p.values.keep_order,
                    &mut p.values.keep_drawn,
                    &mut p.values.shuffles,
                    p.keeps.len(),
                ),
            };
            let keep = &p.keeps[e];
            which = kept_from + e;
            ex = keep.ex.as_example();
            rows = [0, keep.row, 0];
            on = [false, true, false];
        }
        let mut masks = [0u64; 3];
        for x in &p.taken {
            if on[x.key as usize] {
                masks[x.key as usize] |= 1u64 << p.moe[x.slot];
            }
        }
        for x in &p.joint.joint {
            if on[1] {
                masks[1] |= 1u64 << p.moe[x.slot];
            }
        }
        if masks[0] | masks[1] | masks[2] == 0 {
            // no neuron reaches it: nothing to guard
            if !own && !join {
                let at = which - kept_from;
                p.values.keep_loss[at] = 0.0;
            }
            p.values.idle += 1;
            continue;
        }
        // its outputs scaled as a wording that fires them less would see them
        let scale = WEAKEST + (1.0 - WEAKEST) * unit(p.values.round, i + 1);
        drawn.push(Drawn {
            own,
            joint: join,
            which,
            ids: ex.ids.to_vec(),
            start: ex.start as usize,
            decide: ex.decide as usize,
            scale,
            nudge: Nudge { layers: masks, rows },
        });
    }
    let n = drawn.len();
    let mut vals = p.values.adam[..k * d].to_vec();
    let mut grad = vec![0f32; k * d];
    // the neurons as they are now in the forward, the open fact's scaled on
    // each answer's rows
    put::<T, H>(p, host, family, &vals)?;
    p.open(t);
    let mut seqs: Vec<Seq<'_>> = drawn.iter().map(Drawn::seq).collect();
    let which: Vec<usize> = drawn.iter().map(|dr| dr.which).collect();
    {
        let mut prefixes = std::mem::take(&mut p.values.prefixes);
        prefix::use_(t, &mut prefixes, &mut seqs, &which).map_err(ValueError::Trainer)?;
        p.values.prefixes = prefixes;
    }
    let mut at = 0;
    while at < n {
        let m = pack::fits(t, &seqs[at..n]);
        for (qi, q) in seqs[at..][..m].iter().enumerate() {
            for (key, mask) in q.nudge.layers.iter().enumerate() {
                let mut bits = *mask;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    t.delta_at(qi, key, b).fill(0.0);
                    bits &= bits - 1;
                }
            }
        }
        let mut got = vec![StepResult::default(); m];
        t.pass(&seqs[at..][..m], Mode::Target, pack::TURN, &mut got[..m])
            .map_err(ValueError::Trainer)?;
        for idx in 0..m {
            let dr = drawn[at + idx].clone();
            let r = got[idx];
            absorb(p, t, family, &dr, idx, r, &mut grad);
            let mut prefixes = std::mem::take(&mut p.values.prefixes);
            let sp = t.pass_spans()[idx];
            prefix::learn(p, t, &mut prefixes, &seqs[at + idx], &sp, dr.which);
            p.values.prefixes = prefixes;
        }
        at += m;
    }
    pocket_correction::add(p, t, family, &mut grad, take).map_err(ValueError::Correction)?;
    let mean = p.values.loss / take as f32;
    let kept = p.values.kept / keeps.max(1) as f32;
    let joined = p.values.joint / joins.max(1) as f32;
    let round = p.values.round;
    p.values.running = if round == 0 { mean } else { 0.7 * p.values.running + 0.3 * mean };
    p.values.keep_running = if round == 0 { kept } else { 0.7 * p.values.keep_running + 0.3 * kept };
    p.values.joint_running = if round == 0 { joined } else { 0.7 * p.values.joint_running + 0.3 * joined };
    if round == 0 {
        p.values.first_loss = mean;
    }
    p.values.loss = 0.0;
    p.values.kept = 0.0;
    p.values.joint = 0.0;
    p.at = 0;
    p.values.round += 1;
    if p.values.round <= VALUE_STEPS {
        adam(&mut p.values, &mut vals, &grad, k, d, take + joins + keeps);
    }
    grad.fill(0.0);
    p.values.adam[..k * d].copy_from_slice(&vals);
    if (p.values.round % JUDGE_EVERY == 0 || p.values.round > VALUE_STEPS)
        && p.held.is_empty()
        && p.values.round > VALUE_STEPS
    {
        return finish(p, t, host, family, &vals);
    }
    if (p.values.round % JUDGE_EVERY == 0 || p.values.round > VALUE_STEPS) && !p.held.is_empty() {
        put::<T, H>(p, host, family, &vals)?;
        p.values.judging = true;
        p.values.held_loss = 0.0;
    }
    Ok(false)
}

/// The held-out answers' loss with the outputs as they are; the best kept,
/// done once it stops falling.
fn judge_once<T, H>(
    p: &mut Buffers,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<bool, ValueError<<T as PackedTrainer>::Error>>
where
    T: ValueTrainer,
    H: PocketHost<Error = <T as PackedTrainer>::Error>,
{
    let held: Vec<Example<'_>> = p.held.iter().map(|e| e.as_example()).collect();
    let mut got = vec![StepResult::default(); held.len()];
    pack::read(t, &held, Mode::Loss, &mut got).map_err(ValueError::Trainer)?;
    p.values.held_loss = 0.0;
    for r in &got {
        p.values.held_loss += r.loss;
    }
    let loss = p.values.held_loss / p.held.len() as f32;
    p.values.judging = false;
    p.at = 0;
    let k = p.taken.len() + p.joint.joint.len();
    let mut vals = p.values.adam[..k * p.hidden].to_vec();
    if loss < p.values.best_held {
        p.values.best_held = loss;
        p.values.best_step = p.values.round;
        p.values.stale = 0;
        p.values.best.clear();
        p.values.best.extend_from_slice(&vals);
    } else {
        p.values.stale += 1;
    }
    if p.values.round > VALUE_STEPS
        || (p.values.round >= MIN_VALUE_STEPS && p.values.stale >= PATIENCE)
    {
        if p.values.best.len() == vals.len() {
            vals.copy_from_slice(&p.values.best);
        }
        return finish(p, t, host, family, &vals);
    }
    Ok(false)
}

/// The outputs into the pocket's neurons and the forward; the held-out
/// answers judged next.
fn finish<T, H>(
    p: &mut Buffers,
    t: &mut T,
    host: &mut H,
    family: &Family,
    vals: &[f32],
) -> Result<bool, ValueError<<T as PackedTrainer>::Error>>
where
    T: ValueTrainer,
    H: PocketHost<Error = <T as PackedTrainer>::Error>,
{
    put::<T, H>(p, host, family, vals)?;
    pocket_round::as_written(p, host, family).map_err(|_| ValueError::NoKeyedAnswers)?;
    t.set_from(&vec![u32::MAX; p.layers]);
    {
        let mut prefixes = std::mem::take(&mut p.values.prefixes);
        prefix::release(t, &mut prefixes).map_err(ValueError::Trainer)?;
        p.values.prefixes = prefixes;
    }
    p.back = 0;
    p.next(Phase::Check);
    Ok(false)
}

/// The held-out answers judged token for token with the pocket in the
/// forward, side by side; true once judged.
///
/// Upstream: `pocket_values.zig:360  pub fn checkOnce`.
///
/// # Errors
/// The trainer's refusal, or the host's while verifying.
pub fn check_once<T, H>(
    p: &mut Buffers,
    t: &mut T,
    host: &mut H,
    family: &Family,
) -> Result<bool, ValueError<<T as PackedTrainer>::Error>>
where
    T: ValueTrainer,
    H: PocketHost<Error = <T as PackedTrainer>::Error>,
{
    if !p.held.is_empty() {
        let owned = p.held[0].clone();
        let ex = owned.as_example();
        verify_forward(p, t, host, family, &ex)?;
    }
    let held: Vec<Example<'_>> = p.held.iter().map(|e| e.as_example()).collect();
    let mut got = vec![StepResult::default(); held.len()];
    pack::read(t, &held, Mode::Loss, &mut got).map_err(ValueError::Trainer)?;
    for (i, r) in got.iter().enumerate() {
        p.back += r.recalled as usize;
        eprintln!(
            "slide pocket: held-out answer {}: loss {:.3}, {}",
            i + 1,
            r.loss,
            if r.recalled {
                "comes back"
            } else {
                "does not come back"
            }
        );
    }
    eprintln!(
        "slide pocket: {} of {} held-out answers come back token for token, the pocket in the forward",
        p.back,
        p.held.len()
    );
    p.next(Phase::Done);
    Ok(true)
}

/// Logs the forward's change after the fact's lowest neuron on `ex` against
/// its act(x) v, to spot a bad forward.
fn verify_forward<T, H>(
    p: &mut Buffers,
    t: &mut T,
    host: &mut H,
    family: &Family,
    ex: &Example<'_>,
) -> Result<(), ValueError<<T as PackedTrainer>::Error>>
where
    T: ValueTrainer,
    H: PocketHost<Error = <T as PackedTrainer>::Error>,
{
    let d = p.hidden;
    let mut low: Option<crate::pocket::Taken> = None;
    let mut row = 0;
    for x in &p.taken {
        let Some(r) = crate::pocket::key_row(ex, x.key) else {
            continue;
        };
        if low.is_none() || p.moe[x.slot] < p.moe[low.expect("a low neuron").slot] {
            low = Some(*x);
            row = r;
        }
    }
    let Some(k) = low else {
        return Ok(());
    };
    let l = p.moe[k.slot];
    let turn = Turn {
        decide: ex.decide,
        bits: crate::lesson_route::Acting::empty(),
        whole: true,
    };
    // target passes with nothing nudged: both backends keep every residual
    // for the host then
    t.set_nudge(Nudge::default());
    t.step(ex.ids, ex.start, Mode::Target, turn)
        .map_err(ValueError::Trainer)?;
    let with: Vec<f32> = t
        .residual(l + 1, row)
        .iter()
        .map(|b| crate::affine::f32of(*b))
        .collect();
    let mut a = p.act(k.slot, k.neuron, t.normed(l, row), family);
    if family.neuron.gated {
        a *= t.gate_at(l, row);
    }
    let at = (k.slot * p.neurons + k.neuron) * d;
    let saved = p.down[at..][..d].to_vec();
    let want: Vec<f32> = saved.iter().map(|x| a * x).collect();
    p.down[at..][..d].fill(0.0);
    p.upload(
        host,
        l as u32,
        k.slot,
        family.neuron.inputs() == 2,
        family.neuron.sharp,
    )
    .map_err(ValueError::Host)?;
    t.step(ex.ids, ex.start, Mode::Target, turn)
        .map_err(ValueError::Trainer)?;
    let without: Vec<f32> = t
        .residual(l + 1, row)
        .iter()
        .map(|b| crate::affine::f32of(*b))
        .collect();
    p.down[at..][..d].copy_from_slice(&saved);
    p.upload(
        host,
        l as u32,
        k.slot,
        family.neuron.inputs() == 2,
        family.neuron.sharp,
    )
    .map_err(ValueError::Host)?;
    let added: Vec<f32> = with.iter().zip(&without).map(|(w, o)| w - o).collect();
    let gw = subspace::dot(&added, &want);
    let gg = subspace::dot(&added, &added).sqrt();
    let ww = subspace::dot(&want, &want).sqrt();
    eprintln!(
        "slide pocket: at layer {l}, its row: the forward adds {gg:.2}, the neuron by its weights {ww:.2} (activation {a:.2}), cosine {:.3}",
        if gg * ww > 0.0 { gw / (gg * ww) } else { 0.0 }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lesson_examples::Owned;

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
        let step = [Drawn {
            own: false,
            joint: false,
            which: 10 + 3,
            ids: Vec::new(),
            start: 0,
            decide: 0,
            scale: 1.0,
            nudge: Nudge::default(),
        }];
        assert_eq!(worst_keep(&s, &step, 10), Some(1));
        assert_eq!(worst_keep(&s, &[], 10), Some(3));
        for u in [unit(0, 0), unit(1, 2), unit(7, 7)] {
            assert!((0.0..1.0).contains(&u));
        }
        assert_ne!(unit(0, 0), unit(0, 1));
    }

    struct Fake {
        spans: Vec<Span>,
        push: Vec<f32>,
        delta: Vec<f32>,
        normed: Vec<u16>,
        residual: Vec<u16>,
        from: Vec<u32>,
        probe: crate::pocket_locate::Probe,
    }

    impl PackedTrainer for Fake {
        type Error = ();

        fn packs(&self) -> bool {
            true
        }

        fn span_count(&self) -> usize {
            self.spans.len()
        }

        fn pack(&self) -> usize {
            64
        }

        fn pass(
            &mut self,
            _seqs: &[Seq<'_>],
            _mode: Mode,
            _turn: Turn,
            out: &mut [StepResult],
        ) -> Result<(), ()> {
            for o in out {
                *o = StepResult {
                    loss: 1.0,
                    recalled: false,
                };
            }
            Ok(())
        }
    }

    impl Trainer for Fake {
        fn prefixes_most(&self) -> usize {
            8
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }

        fn normed(&mut self, _layer: usize, row: usize) -> &[u16] {
            &self.normed[row..row + 1]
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

        fn pass_spans(&self) -> &[Span] {
            &self.spans
        }
        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            _ex: &crate::lesson_examples::Example<'_>,
            _layer: Option<usize>,
            _row: usize,
        ) -> Result<f32, ()> {
            Ok(0.0)
        }

        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config::default()
        }

        fn set_nudge(&mut self, _nudge: Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut self.delta
        }

        fn push(&self) -> &[f32] {
            &self.push
        }

        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: Mode,
            _turn: Turn,
        ) -> Result<StepResult, ()> {
            Ok(StepResult::default())
        }

        fn residual(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &self.residual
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

    impl ValueTrainer for Fake {
        fn push_at(&self, _i: usize, _key: usize, _layer: usize) -> &[f32] {
            &self.push
        }

        fn delta_at(&mut self, _i: usize, _key: usize, _layer: usize) -> &mut [f32] {
            &mut self.delta
        }

        fn gate_at(&self, _layer: usize, _row: usize) -> f32 {
            0.0
        }

        fn set_from(&mut self, from: &[u32]) {
            self.from = from.to_vec();
        }
    }

    struct NoHost;

    impl PocketHost for NoHost {
        type Error = ();

        fn pocket(&mut self, _: u32, _: &[f32], _: &[f32], _: usize) -> Result<(), ()> {
            Ok(())
        }

        fn pocket_swiglu(
            &mut self,
            _: u32,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: usize,
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    /// Upstream has no walk; this one runs one output step and the finish.
    #[test]
    fn a_step_fits_the_outputs_and_finishes() {
        let ids = [0u32, 1, 2, 3];
        let ex = Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            ..Example::default()
        };
        let mut p = Buffers::new(64, 64, 1);
        p.moe.push(0);
        p.used[0] = 1;
        p.layers = 1;
        p.answered.push(Owned::from(&ex));
        p.split = [10, 0, 0];
        p.taken.push(crate::pocket::Taken {
            slot: 0,
            neuron: 0,
            key: Key::Reply,
        });
        p.up.fill(1.0);
        p.down.fill(1.0);
        p.values.begin(1, 64, 1);
        let mut t = Fake {
            spans: vec![Span {
                at: 0,
                rows: 4,
                ..Span::default()
            }],
            push: vec![1.0; 64],
            delta: vec![0.0; 64],
            normed: vec![0x3f80; 64 * 8],
            residual: vec![0x3f80; 64],
            from: Vec::new(),
            probe: crate::pocket_locate::Probe::default(),
        };
        let mut host = NoHost;
        assert!(
            !value_once(&mut p, &mut t, &mut host, &crate::families::NEMOTRON_H)
                .expect("a step")
        );
        assert_eq!(p.values.round, 1);
        p.values.round = VALUE_STEPS + 1;
        assert!(
            !value_once(&mut p, &mut t, &mut host, &crate::families::NEMOTRON_H)
                .expect("finishing")
        );
        assert_eq!(p.phase, Phase::Check);
        p.held.push(Owned::from(&ex));
        assert!(
            check_once(&mut p, &mut t, &mut host, &crate::families::NEMOTRON_H).expect("checked")
        );
        assert_eq!(p.phase, Phase::Done);
        assert_eq!(p.back, 0);
    }

}
