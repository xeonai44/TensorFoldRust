//! A fact written at its subject: rank-one changes to a few shared-expert
//! down projections, other keys' outputs kept.
//!
//! Partial port of `zig/src/living/editor.zig` (433 lines): the preconditioned
//! solves the editor's rank-one change uses. The `Editor` state machine and
//! its trainer/host seams follow with them.

use crate::lesson_examples::{pick, Example, Owned};
use crate::lesson_route::{Acting, Turn};
use crate::subspace;
use crate::train_mode::{Mode, Nudge};
use crate::trainer::Trainer;

/// The kept keys' mean second moment against a fact's own key, when a change
/// is solved.
///
/// Upstream: `editor.zig:16  const hold`.
const HOLD: f32 = 1e2;

/// An earlier fact's key against one kept row: it must keep its output
/// exactly.
///
/// Upstream: `editor.zig:17  const history_weight`.
const HISTORY_WEIGHT: f32 = 1e3;

/// The MoE layers a fact's change is spread over, first to last.
///
/// Upstream: `editor.zig:12  pub const layers`.
pub const LAYERS: [usize; 3] = [13, 15, 17];

const TARGET_LAYER: usize = LAYERS[LAYERS.len() - 1];

/// Adam steps on the nudge that makes the fact's answers come out.
const TARGET_STEPS: usize = 30;

/// Each nudge step's size against the residual's.
const REACH: f32 = 0.1;

/// The nudge's squared size against the residual's, added to its loss.
const DECAY: f32 = 0.5;

/// The nudge's size at most, against the residual's.
const FURTHEST: f32 = 4.0;

/// A mean answer loss low enough that the nudge stops early.
const ENOUGH: f32 = 0.05;

/// Where an editor is in a lesson.
///
/// Upstream: `editor.zig:22  const Phase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    Kept,
    Facts,
    Target,
    Edits,
    #[default]
    Done,
}

/// One layer's down-projection site: the two learned factors and their dims.
pub struct Site<'a> {
    pub a: &'a mut [f32],
    pub b: &'a mut [f32],
    pub in_dim: usize,
    pub out_dim: usize,
}

/// One layer's quantized codes and their scales and biases.
pub struct Codes<'a> {
    pub words: &'a mut [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
}

/// The shard host an editor writes its change through.
pub trait EditorHost {
    /// The host's refusal.
    type Error;

    /// Layer `layer`'s codes.
    ///
    /// # Errors
    /// The host's refusal.
    fn codes(&mut self, layer: usize) -> Result<Codes<'_>, Self::Error>;

    /// Rounds the change into `fresh`; returns how many codes changed.
    ///
    /// # Errors
    /// The host's refusal.
    #[allow(clippy::too_many_arguments)]
    fn add_rounded(
        &mut self,
        fresh: &mut [u32],
        scales: &[u16],
        biases: &[u16],
        d: usize,
        w: usize,
        delta: &[f32],
        h: &[f32],
        add: f32,
    ) -> Result<usize, Self::Error>;

    /// Publishes layer `layer`.
    ///
    /// # Errors
    /// The host's refusal.
    fn commit(&mut self, layer: usize) -> Result<(), Self::Error>;
}

/// A lesson's acting lessons and flags for a step: every lesson kept so far
/// and, once written, this one.
///
/// Upstream: `editor.zig:25  pub const Acting`.
pub type ActingSet = Acting;

/// h = hold X^T X / rows + history_weight H^T H; returns the fold's diagonal
/// add: a hundredth of the kept part's mean.
///
/// Upstream: `editor.zig:306  fn secondMoment`. The column workers are run in
/// order; each column's sum is over the rows in order either way.
pub fn second_moment(x: &[f32], hist: &[f32], w: usize, h: &mut [f32]) -> f32 {
    let rows = x.len() / w;
    let scale = HOLD / rows.max(1) as f32;
    h[..w * w].fill(0.0);
    for r in 0..rows {
        let v = &x[r * w..][..w];
        for i in 0..w {
            let f = scale * v[i];
            if f != 0.0 {
                subspace::axpy(&mut h[i * w..][..w], f, v);
            }
        }
    }
    let mut mean: f32 = 0.0;
    for i in 0..w {
        mean += h[i * w + i];
    }
    let hist_rows = hist.len() / w;
    for r in 0..hist_rows {
        let v = &hist[r * w..][..w];
        for i in 0..w {
            let f = HISTORY_WEIGHT * v[i];
            if f != 0.0 {
                subspace::axpy(&mut h[i * w..][..w], f, v);
            }
        }
    }
    if mean == 0.0 {
        // nothing kept: the facts' keys set it after all
        for i in 0..w {
            mean += h[i * w + i];
        }
    }
    1e-2 * mean / w as f32 + 1e-12
}

/// u = C^-1 k, C = hold X^T X / rows + history_weight H^T H + mu I (X kept
/// keys, H facts'), by preconditioned CG.
///
/// Upstream: `editor.zig:336  fn solve`.
pub fn solve(x: &[f32], h: &[f32], w: usize, k: &[f32], u: &mut [f32]) {
    let rows = x.len() / w;
    let hist = h.len() / w;
    let mut diag = vec![0f32; w];
    let mut r = vec![0f32; w];
    let mut z = vec![0f32; w];
    let mut p = vec![0f32; w];
    let mut ap = vec![0f32; w];
    let scale = HOLD / rows.max(1) as f32;
    for i in 0..rows {
        for (dg, v) in diag.iter_mut().zip(&x[i * w..][..w]) {
            *dg += scale * v * v;
        }
    }
    for i in 0..hist {
        for (dg, v) in diag.iter_mut().zip(&h[i * w..][..w]) {
            *dg += HISTORY_WEIGHT * v * v;
        }
    }
    let mut mean: f32 = 0.0;
    for dg in &diag {
        mean += dg;
    }
    let mu = 1e-2 * mean / w as f32 + 1e-12;
    for dg in diag.iter_mut() {
        *dg += mu;
    }
    u.fill(0.0);
    r.copy_from_slice(k);
    for i in 0..w {
        z[i] = r[i] / diag[i];
    }
    p.copy_from_slice(&z);
    let mut rz = subspace::dot(&r, &z);
    let stop = 1e-4 * subspace::dot(k, k).sqrt();
    for _ in 0..400 {
        apply(x, scale, h, w, mu, &p, &mut ap);
        let pap = subspace::dot(&p, &ap);
        if pap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            break;
        }
        let alpha = rz / pap;
        if !alpha.is_finite() {
            break;
        }
        subspace::axpy(u, alpha, &p);
        subspace::axpy(&mut r, -alpha, &ap);
        if subspace::dot(&r, &r).sqrt() < stop {
            break;
        }
        for i in 0..w {
            z[i] = r[i] / diag[i];
        }
        let rz2 = subspace::dot(&r, &z);
        for i in 0..w {
            p[i] = z[i] + rz2 / rz * p[i];
        }
        rz = rz2;
    }
    for v in u.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
}

/// ap = C p, with C as [`solve`] holds it.
///
/// Upstream: `editor.zig:384  fn apply`. The worker parts are summed in
/// worker order.
pub fn apply(x: &[f32], scale: f32, h: &[f32], w: usize, mu: f32, p: &[f32], ap: &mut [f32]) {
    let n = x.len() / w;
    let hn = h.len() / w;
    let mut total = vec![0f32; w];
    for i in 0..n + hn {
        let (v, coef) = if i < n {
            (&x[i * w..][..w], scale)
        } else {
            (&h[(i - n) * w..][..w], HISTORY_WEIGHT)
        };
        let cf = coef * subspace::dot(v, p);
        subspace::axpy(&mut total, cf, v);
    }
    for i in 0..w {
        ap[i] = mu * p[i] + total[i];
    }
}

/// A lesson's rank-one change to a few shared-expert down projections.
///
/// Upstream: `editor.zig:29  pub fn Editor(comptime T: type)`.
#[derive(Debug, Default)]
pub struct Editor {
    /// Each layer's kept keys [rows, W], this lesson's.
    pub kept: [Vec<f32>; LAYERS.len()],
    /// Each layer's keys of every fact written so far.
    pub history: [Vec<f32>; LAYERS.len()],
    /// The fact's examples that have a subject row, those with answers first.
    pub facts: Vec<Owned>,
    /// `facts[0..answered]` have answers: the nudge is found on those, the
    /// key read on all.
    pub answered: usize,
    /// The examples whose outputs the change must keep.
    pub stay: Vec<Vec<Owned>>,
    /// [facts, layers, W]: each example's key at each layer, as last read.
    pub keys: Vec<f32>,
    /// [facts, D]: the residual after the target layer at the subject row,
    /// unchanged.
    pub base: Vec<f32>,
    /// [facts, D]: the same as last read.
    pub now: Vec<f32>,
    /// [4, D]: the nudge, its Adam moments, and a round's gradient.
    pub delta: Vec<f32>,
    pub phase: Phase,
    pub at: usize,
    pub round: usize,
    pub loss: f32,
    pub first_loss: f32,
    pub last_loss: f32,
    /// The subject rows' mean residual length after the target layer.
    pub size: f32,
}

impl Editor {
    /// Examples naming a subject (`answered` set the nudge, `asked` add keys)
    /// and ones to keep; false if too few.
    ///
    /// Upstream: `editor.zig:61  pub fn begin`.
    pub fn begin(
        &mut self,
        answered: &[&[Example<'_>]],
        asked: &[&[Example<'_>]],
        stay: &[&[Example<'_>]],
    ) -> bool {
        self.facts.clear();
        for xs in answered {
            for ex in *xs {
                if ex.subject > 0 && ex.subject < ex.start {
                    self.facts.push(Owned::from(ex));
                }
            }
        }
        self.answered = self.facts.len();
        if self.answered < 2 {
            return false;
        }
        for xs in asked {
            for ex in *xs {
                if ex.subject > 0 && ex.subject < ex.start {
                    self.facts.push(Owned::from(ex));
                }
            }
        }
        for k in &mut self.kept {
            k.clear();
        }
        self.stay = stay.iter().map(|xs| xs.iter().map(Owned::from).collect()).collect();
        self.next(Phase::Kept);
        true
    }

    /// One unit (keys, a nudge step or a layer's change) run with `acting`;
    /// true once every layer has its change.
    ///
    /// Upstream: `editor.zig:74  pub fn step`.
    ///
    /// # Errors
    /// The trainer's refusal.
    pub fn step<T: Trainer>(
        &mut self,
        t: &mut T,
        acting: Acting,
    ) -> Result<bool, T::Error> {
        match self.phase {
            Phase::Kept => self.kept_once(t, acting),
            Phase::Facts => self.facts_once(t, acting),
            Phase::Target => self.target_once(t, acting),
            Phase::Edits => self.edits_once(t, acting),
            Phase::Done => Ok(true),
        }
    }

    /// The fact's keys joined to every layer's history, once its lesson
    /// stays: later facts keep its outputs.
    ///
    /// Upstream: `editor.zig:85  pub fn settle`.
    pub fn settle(&mut self) {
        let w = self.key_width();
        if w == 0 {
            return;
        }
        for i in 0..self.facts.len() {
            for j in 0..LAYERS.len() {
                let from = (i * LAYERS.len() + j) * w;
                let rows = self.keys[from..][..w].to_vec();
                self.history[j].extend_from_slice(&rows);
            }
        }
    }

    /// The kept edit rounded into each layer's codes, all before any write.
    ///
    /// Upstream: `editor.zig:94  pub fn fold`.
    ///
    /// # Errors
    /// The trainer's or the host's refusal.
    pub fn fold<T, H>(&mut self, t: &mut T, host: &mut H) -> Result<(), <T as crate::pocket_pack::PackedTrainer>::Error>
    where
        T: Trainer,
        H: EditorHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        let c = t.config();
        let w = c.shared_width;
        let d = c.hidden;
        let mut h = vec![0f32; w * w];
        let mut delta = vec![0f32; d * w];
        let mut fresh: Vec<Vec<u32>> = Vec::with_capacity(LAYERS.len());
        let first = t.sites_first();
        for (j, l) in LAYERS.iter().enumerate() {
            let site = t.site(*l);
            let a = &site.a[first * site.in_dim..][..site.in_dim];
            let b = &site.b[first * site.out_dim..][..site.out_dim];
            for o in 0..d {
                for (x, ai) in delta[o * w..][..w].iter_mut().zip(a.iter()) {
                    *x = crate::learn_shape::SCALE * b[o] * ai;
                }
            }
            let add = second_moment(&self.kept[j], &self.history[j], w, &mut h);
            let (mut words, scales, biases) = {
                let codes = host.codes(*l)?;
                (
                    codes.words.to_vec(),
                    codes.scales.to_vec(),
                    codes.biases.to_vec(),
                )
            };
            let changed = host.add_rounded(&mut words, &scales, &biases, d, w, &delta, &h, add)?;
            fresh.push(words);
            eprintln!(
                "slide: layer {l}'s down projection takes the change in {changed} of its {} codes",
                d * w
            );
        }
        for (j, l) in LAYERS.iter().enumerate() {
            host.codes(*l)?.words.copy_from_slice(&fresh[j]);
            host.commit(*l)?;
        }
        Ok(())
    }

    fn key_width(&self) -> usize {
        if self.facts.is_empty() {
            0
        } else {
            self.keys.len() / (self.facts.len() * LAYERS.len())
        }
    }

    fn turn(ex: &Example<'_>, acting: Acting) -> Turn {
        Turn {
            decide: ex.decide,
            bits: acting,
            whole: true,
        }
    }

    fn kept_once<T: Trainer>(
        &mut self,
        t: &mut T,
        acting: Acting,
    ) -> Result<bool, T::Error> {
        let n: usize = self.stay.iter().map(|xs| xs.len()).sum();
        if self.at == n {
            self.next(Phase::Facts);
            return Ok(false);
        }
        let lists: Vec<Vec<Example<'_>>> = self
            .stay
            .iter()
            .map(|xs| xs.iter().map(Owned::as_example).collect())
            .collect();
        let refs: Vec<&[Example<'_>]> = lists.iter().map(|xs| xs.as_slice()).collect();
        let ex = pick(&refs, self.at);
        self.at += 1;
        t.step(ex.ids, ex.start, Mode::Keys, Self::turn(&ex, acting))?;
        for (l, kept) in self.kept.iter_mut().enumerate() {
            for r in 0..ex.ids.len() - 1 {
                widen(kept, t.key(l, r));
            }
        }
        Ok(false)
    }

    fn facts_once<T: Trainer>(
        &mut self,
        t: &mut T,
        acting: Acting,
    ) -> Result<bool, T::Error> {
        let c = t.config();
        if self.at == 0 {
            self.keys.clear();
            self.base.clear();
            self.keys
                .resize(self.facts.len() * LAYERS.len() * c.shared_width, 0.0);
            self.base.resize(self.facts.len() * c.hidden, 0.0);
        }
        if self.at == self.facts.len() {
            self.now.clear();
            self.now.extend_from_slice(&self.base);
            self.size = 0.0;
            for i in 0..self.answered {
                let row = &self.base[i * c.hidden..][..c.hidden];
                self.size += subspace::dot(row, row).sqrt();
            }
            self.size /= self.answered as f32;
            self.delta.clear();
            self.delta.resize(4 * c.hidden, 0.0);
            self.next(Phase::Target);
            return Ok(false);
        }
        let i = self.at;
        self.at += 1;
        self.read(t, i, None, acting, true)?;
        Ok(false)
    }

    /// Example i's key at every layer (or only layer `only`) and its
    /// residual after the target layer, as now.
    fn read<T: Trainer>(
        &mut self,
        t: &mut T,
        i: usize,
        only: Option<usize>,
        acting: Acting,
        unchanged: bool,
    ) -> Result<(), T::Error> {
        let c = t.config();
        let ex = self.facts[i].clone();
        let ex = ex.as_example();
        t.step(ex.ids, ex.start, Mode::Keys, Self::turn(&ex, acting))?;
        for (l, j) in LAYERS.iter().zip(0..) {
            if let Some(o) = only {
                if o != j {
                    continue;
                }
            }
            let from = (i * LAYERS.len() + j) * c.shared_width;
            for (o, b) in self.keys[from..][..c.shared_width]
                .iter_mut()
                .zip(t.key(*l, ex.subject as usize))
            {
                *o = crate::affine::f32of(*b);
            }
        }
        let into = if unchanged {
            &mut self.base
        } else {
            &mut self.now
        };
        for (o, b) in into[i * c.hidden..][..c.hidden]
            .iter_mut()
            .zip(t.residual(TARGET_LAYER + 1, ex.subject as usize))
        {
            *o = crate::affine::f32of(*b);
        }
        Ok(())
    }

    fn target_once<T: Trainer>(
        &mut self,
        t: &mut T,
        acting: Acting,
    ) -> Result<bool, T::Error> {
        let d = t.config().hidden;
        let (front, back) = self.delta.split_at_mut(3 * d);
        let delta = &mut front[0..d];
        let grad = &mut back[0..d];
        if self.at == 0 {
            grad.fill(0.0);
        }
        if self.at < self.answered {
            let ex_owned = self.facts[self.at].clone();
            let ex = ex_owned.as_example();
            self.at += 1;
            t.set_nudge(Nudge {
                layers: [1u64 << TARGET_LAYER, 0, 0],
                rows: [ex.subject as usize, 0, 0],
            });
            t.delta()[TARGET_LAYER * d..][..d].copy_from_slice(delta);
            let got = t.step(ex.ids, ex.start, Mode::Target, Self::turn(&ex, acting))?;
            self.loss += got.loss;
            for (g, push) in grad
                .iter_mut()
                .zip(&t.push()[TARGET_LAYER * d..][..d])
            {
                *g += push;
            }
            return Ok(false);
        }
        let n = self.answered as f32;
        let mean = self.loss / n;
        if self.round == 0 {
            self.first_loss = mean;
        }
        self.loss = 0.0;
        self.at = 0;
        self.round += 1;
        if mean < ENOUGH || self.round > TARGET_STEPS {
            self.last_loss = mean;
            eprintln!(
                "slide: the subject's target found in {} steps, the answers' loss {:.3} to {:.3}, its nudge {:.2} of the residual",
                self.round - 1,
                self.first_loss,
                mean,
                subspace::dot(delta, delta).sqrt() / self.size
            );
            self.next(Phase::Edits);
            return Ok(false);
        }
        let (front, back) = self.delta.split_at_mut(d);
        let delta = &mut front[..d];
        let (m, rest) = back.split_at_mut(d);
        let (v, grad) = rest.split_at_mut(d);
        let grad = &mut grad[..d];
        let lr = REACH * self.size / (d as f32).sqrt();
        let t1 = self.round as f32;
        for (((x, mm), vv), g0) in delta.iter_mut().zip(m.iter_mut()).zip(v.iter_mut()).zip(grad.iter()) {
            let g = g0 / n + 2.0 * DECAY * *x / (self.size * self.size);
            *mm = 0.9 * *mm + 0.1 * g;
            *vv = 0.999 * *vv + 0.001 * g * g;
            let mh = *mm / (1.0 - 0.9f32.powf(t1));
            let vh = *vv / (1.0 - 0.999f32.powf(t1));
            *x -= lr * mh / (vh.sqrt() + 1e-8);
        }
        let len = subspace::dot(delta, delta).sqrt();
        if len > FURTHEST * self.size {
            for x in delta.iter_mut() {
                *x *= FURTHEST * self.size / len;
            }
        }
        Ok(false)
    }

    fn edits_once<T: Trainer>(
        &mut self,
        t: &mut T,
        acting: Acting,
    ) -> Result<bool, T::Error> {
        if self.round == LAYERS.len() {
            self.next(Phase::Done);
            return Ok(true);
        }
        if self.at < self.facts.len() {
            let i = self.at;
            self.at += 1;
            self.read(t, i, Some(self.round), acting, false)?;
            return Ok(false);
        }
        self.edit(t, self.round, acting)?;
        self.at = 0;
        self.round += 1;
        Ok(false)
    }

    /// Layer j's rank-one change: the mean key sent to its share of the nudge
    /// left, kept and earlier keys held.
    fn edit<T: Trainer>(
        &mut self,
        t: &mut T,
        j: usize,
        acting: Acting,
    ) -> Result<(), T::Error> {
        let c = t.config();
        let w = c.shared_width;
        let d = c.hidden;
        let n = self.facts.len() as f32;
        let na = self.answered as f32;
        let mut key = vec![0f32; w];
        let mut u = vec![0f32; w];
        let mut left = vec![0f32; d];
        for i in 0..self.facts.len() {
            let at = (i * LAYERS.len() + j) * w;
            subspace::axpy(&mut key, 1.0 / n, &self.keys[at..][..w]);
        }
        for i in 0..self.answered {
            for (o, ((b, now), dl)) in left.iter_mut().zip(
                self.base[i * d..][..d]
                    .iter()
                    .zip(self.now[i * d..][..d].iter())
                    .zip(self.delta[0..d].iter()),
            ) {
                *o += (b + dl - now) / na;
            }
        }
        let share = (LAYERS.len() - j) as f32;
        for o in left.iter_mut() {
            *o /= share;
        }
        solve(&self.kept[j], &self.history[j], w, &key, &mut u);
        let s = subspace::dot(&key, &u);
        let first = t.sites_first();
        let site = t.site(LAYERS[j]);
        {
            let a = &mut site.a[first * site.in_dim..][..site.in_dim];
            for (o, x) in a.iter_mut().zip(&u) {
                *o = x / (1.0 + s);
            }
        }
        {
            let b = &mut site.b[first * site.out_dim..][..site.out_dim];
            for (o, x) in b.iter_mut().zip(&left) {
                *o = x / crate::learn_shape::SCALE;
            }
        }
        t.attach();
        let mut loss: f32 = 0.0;
        for fact in &self.facts[..self.answered] {
            let ex_owned = fact.clone();
            let ex = ex_owned.as_example();
            loss += t.step(ex.ids, ex.start, Mode::Loss, Self::turn(&ex, acting))?.loss;
        }
        eprintln!(
            "slide: change at layer {}: the key's reach over the kept rows {:.1}, its change {:.2} of the residual; the answers' loss with it {:.3} (the nudge's {:.3})",
            LAYERS[j],
            s,
            subspace::dot(&left, &left).sqrt() / self.size,
            loss / na,
            self.last_loss
        );
        Ok(())
    }

    fn next(&mut self, phase: Phase) {
        self.phase = phase;
        self.at = 0;
        self.round = 0;
        self.loss = 0.0;
    }
}

/// A bf16's value.
fn bf(b: u16) -> f32 {
    crate::affine::f32of(b)
}

/// A bf16 row appended as f32.
fn widen(rows: &mut Vec<f32>, from: &[u16]) {
    rows.extend(from.iter().map(|b| bf(*b)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train_mode::{Result as StepResult, Seq, Span};
    use crate::trainer::Config;

    /// A deterministic stand-in for Zig's seeded PRNG.
    struct Rng(u64);

    impl Rng {
        fn float(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    /// Upstream: `editor.zig:409  test "the solve inverts the kept rows' held
    /// second moment, earlier facts' keys among them"`.
    #[test]
    fn the_solve_inverts_the_held_second_moment() {
        let w = 16;
        let mut rng = Rng(3);
        let mut x = vec![0f32; 40 * w];
        let mut h = vec![0f32; 3 * w];
        for v in x.iter_mut() {
            *v = rng.float() - 0.5;
        }
        for v in h.iter_mut() {
            *v = rng.float() - 0.5;
        }
        let k: Vec<f32> = (0..w).map(|i| (i % 3) as f32).collect();
        let mut u = vec![0f32; w];
        solve(&x, &h, w, &k, &mut u);
        let mut diag_mean: f32 = 0.0;
        for i in 0..w {
            for r in 0..40 {
                diag_mean += HOLD / 40.0 * x[r * w + i] * x[r * w + i];
            }
            for r in 0..3 {
                diag_mean += HISTORY_WEIGHT * h[r * w + i] * h[r * w + i];
            }
        }
        let mu = 1e-2 * diag_mean / w as f32 + 1e-12;
        for i in 0..w {
            let mut s = mu * u[i];
            for r in 0..40 {
                s += HOLD / 40.0 * x[r * w + i] * subspace::dot(&x[r * w..][..w], &u);
            }
            for r in 0..3 {
                s += HISTORY_WEIGHT * h[r * w + i] * subspace::dot(&h[r * w..][..w], &u);
            }
            assert!(
                (k[i] - s).abs() <= 2e-2 * (1.0 + k[i].abs()),
                "row {i}: {} vs {s}",
                k[i]
            );
        }
    }
    struct Fake {
        cfg: Config,
        probe: crate::pocket_locate::Probe,
        spans: Vec<Span>,
        key: Vec<u16>,
        residual: Vec<u16>,
        delta: Vec<f32>,
        push: Vec<f32>,
        a: Vec<f32>,
        b: Vec<f32>,
        attached: usize,
    }

    impl crate::pocket_pack::PackedTrainer for Fake {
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
                *o = StepResult::default();
            }
            Ok(())
        }
    }

    impl Trainer for Fake {
        fn config(&self) -> Config {
            self.cfg.clone()
        }

        fn pass_spans(&self) -> &[Span] {
            &self.spans
        }


        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: Mode,
            _turn: Turn,
        ) -> Result<StepResult, ()> {
            Ok(StepResult {
                loss: 0.01,
                recalled: false,
            })
        }

        fn key(&self, _layer: usize, _row: usize) -> &[u16] {
            &self.key
        }

        fn residual(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &self.residual
        }

        fn set_nudge(&mut self, _nudge: Nudge) {}

        fn delta(&mut self) -> &mut [f32] {
            &mut self.delta
        }

        fn push(&self) -> &[f32] {
            &self.push
        }

        fn sites_first(&self) -> usize {
            0
        }

        fn sites_cap(&self) -> usize {
            1
        }

        fn site(&mut self, _layer: usize) -> Site<'_> {
            Site {
                a: &mut self.a,
                b: &mut self.b,
                in_dim: 4,
                out_dim: 4,
            }
        }

        fn attach(&mut self) {
            self.attached += 1;
        }
        fn normed(&mut self, _layer: usize, _row: usize) -> &[u16] {
            &[]
        }

        fn prefixes_most(&self) -> usize {
            0
        }

        fn prefix_slots(&mut self, _n: u32) -> Result<(), ()> {
            Ok(())
        }

        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }

        fn causal_logit(
            &mut self,
            _ex: &Example<'_>,
            _layer: Option<usize>,
            _row: usize,
        ) -> Result<f32, ()> {
            Ok(0.0)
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

    /// Upstream has no walk for the state machine; this one drives a whole
    /// lesson through its phases.
    #[test]
    fn a_lesson_runs_to_its_edits() {
        let ids = [0u32, 1, 2, 3, 4];
        let ex = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            ..Example::default()
        };
        let mut e = Editor::default();
        assert!(e.begin(&[&[ex, ex]], &[], &[&[ex]]));
        assert_eq!(e.answered, 2);
        let mut t = Fake {
            probe: crate::pocket_locate::Probe::default(),
            cfg: Config {
                layers: 20,
                hidden: 4,
                shared_width: 4,
                ..Config::default()
            },
            spans: vec![Span::default()],
            key: vec![0x3f80; 4],
            residual: vec![0x3f80; 4],
            delta: vec![0.0; 20 * 4],
            push: vec![0.1; 20 * 4],
            a: vec![0.0; 4],
            b: vec![0.0; 4],
            attached: 0,
        };
        let acting = Acting::empty();
        let mut steps = 0;
        while !e.step(&mut t, acting).expect("a step") && steps < 400 {
            steps += 1;
        }
        assert_eq!(e.phase, Phase::Done);
        assert_eq!(t.attached, LAYERS.len());
        e.settle();
        assert!(e.history.iter().all(|h| !h.is_empty()));

        struct Host {
            words: Vec<u32>,
            scales: Vec<u16>,
            biases: Vec<u16>,
            commits: usize,
        }
        impl EditorHost for Host {
            type Error = ();
            fn codes(&mut self, _layer: usize) -> Result<Codes<'_>, ()> {
                Ok(Codes {
                    words: &mut self.words,
                    scales: &self.scales,
                    biases: &self.biases,
                })
            }
            fn add_rounded(
                &mut self,
                fresh: &mut [u32],
                _scales: &[u16],
                _biases: &[u16],
                _d: usize,
                _w: usize,
                _delta: &[f32],
                _h: &[f32],
                _add: f32,
            ) -> Result<usize, ()> {
                fresh.fill(7);
                Ok(3)
            }
            fn commit(&mut self, _layer: usize) -> Result<(), ()> {
                self.commits += 1;
                Ok(())
            }
        }
        let mut host = Host {
            words: vec![0; 16],
            scales: vec![1; 16],
            biases: vec![0; 16],
            commits: 0,
        };
        e.fold(&mut t, &mut host).expect("folded");
        assert_eq!(host.commits, LAYERS.len());
        assert!(host.words.iter().all(|w| *w == 7));
    }
}
