//! A measure, not a lesson: how far vectors fitted at a few layers bring a
//! fact back (Nemotron's Metal trainer only).
//!
//! Port of `zig/src/living/probe.zig` (186 lines). The trainer is a trait
//! here, so a probe is generic over its backend.

use crate::lesson_examples::Example;
use crate::lesson_route::{Acting, Turn};
use crate::subspace;
use crate::train_mode::{Mode, Nudge};
use crate::trainer::Trainer;

/// The row a setup's vectors go on: the reply's first (the assistant
/// header) or the question's subject.
///
/// Upstream: `probe.zig:11  pub const Row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Decide,
    Subject,
}

const STEPS: usize = 30;
const REACH: f32 = 0.05;
const DECAY: f32 = 0.05;
const FURTHEST: f32 = 3.0;

/// One setup: which row the vectors go on, and the layers they are fitted at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Setup {
    row: Row,
    layers: u64,
}

/// A probe over a trainer.
///
/// Upstream: `probe.zig:19  pub fn Probe(comptime T: type)`.
#[derive(Debug, Default)]
pub struct Probe {
    answered: Vec<crate::lesson_examples::Owned>,
    held: Vec<crate::lesson_examples::Owned>,
    setups: Vec<Setup>,
    setup: usize,
    round: usize,
    at: usize,
    judging: bool,
    loss: f32,
    first: f32,
    /// The answers' loss at the last fitting round.
    final_: f32,
    /// Held-out answers that came back token for token.
    back: usize,
    /// [layers]: the row's mean residual length after each layer.
    size: Vec<f32>,
    /// [4, layers, D]: the vectors, their Adam moments, a round's gradient.
    state: Vec<f32>,
}

impl Probe {
    /// An empty probe.
    ///
    /// Upstream: `probe.zig:39  pub fn init`.
    pub fn new() -> Probe {
        Probe::default()
    }

    /// A lesson's setups: the subject's row at MoE layers 13 to 25, then in
    /// windows of three MoE layers, two apart.
    ///
    /// Upstream: `probe.zig:50  pub fn begin`.
    pub fn begin<T: Trainer>(
        &mut self,
        t: &mut T,
        answered: &[Example<'_>],
        held: &[Example<'_>],
    ) {
        let c = t.config();
        self.answered = answered.iter().map(crate::lesson_examples::Owned::from).collect();
        self.held = held.iter().map(crate::lesson_examples::Owned::from).collect();
        self.setups.clear();
        let mut moe = [0usize; 64];
        let mut count_moe = 0;
        let mut mid: u64 = 0;
        for (l, is_moe) in c.moe.iter().enumerate().take(c.layers - 1) {
            if *is_moe {
                moe[count_moe] = l;
                count_moe += 1;
                if (13..=25).contains(&l) {
                    mid |= 1u64 << l;
                }
            }
        }
        self.setups.push(Setup {
            row: Row::Subject,
            layers: mid,
        });
        let mut w = 0;
        while w + 3 <= count_moe {
            let mut mask: u64 = 0;
            for l in &moe[w..][..3] {
                mask |= 1u64 << l;
            }
            self.setups.push(Setup {
                row: Row::Subject,
                layers: mask,
            });
            w += 2;
        }
        self.setup = 0;
        self.start(t);
    }

    fn start<T: Trainer>(&mut self, t: &T) {
        let c = t.config();
        self.round = 0;
        self.at = 0;
        self.loss = 0.0;
        self.judging = false;
        self.back = 0;
        self.size.clear();
        self.size.resize(c.layers, 0.0);
        self.state.clear();
        self.state.resize(4 * c.layers * c.hidden, 0.0);
    }

    fn row(s: Setup, ex: &Example<'_>) -> Option<usize> {
        match s.row {
            Row::Decide => Some(ex.decide as usize),
            Row::Subject => {
                if ex.subject > 0 && ex.subject < ex.start {
                    Some(ex.subject as usize)
                } else {
                    None
                }
            }
        }
    }

    /// One pass; true once every setup has been fitted and judged.
    ///
    /// Upstream: `probe.zig:95  pub fn step`.
    ///
    /// # Errors
    /// The trainer's refusal.
    pub fn step<T: Trainer>(
        &mut self,
        t: &mut T,
        acting: Acting,
    ) -> Result<bool, T::Error> {
        if self.setup == self.setups.len() {
            return Ok(true);
        }
        let c = t.config();
        let d = c.hidden;
        let n = c.layers * d;
        let s = self.setups[self.setup];
        while self.at < if self.judging { self.held.len() } else { self.answered.len() } {
            let ex_owned = if self.judging {
                self.held[self.at].clone()
            } else {
                self.answered[self.at].clone()
            };
            let ex = ex_owned.as_example();
            self.at += 1;
            let Some(r) = Self::row(s, &ex) else {
                continue;
            };
            t.set_nudge(Nudge {
                layers: [s.layers, 0, 0],
                rows: [r, 0, 0],
            });
            {
                let (vecs, _, _, _) = split_state(&mut self.state, n);
                t.delta().copy_from_slice(vecs);
            }
            let got = t.step(
                ex.ids,
                ex.start,
                Mode::Target,
                Turn {
                    decide: ex.decide,
                    bits: acting,
                    whole: true,
                },
            )?;
            self.loss += got.loss;
            if self.judging {
                self.back += got.recalled as usize;
                return Ok(false);
            }
            let (_, _, _, grad) = split_state(&mut self.state, n);
            for l in 0..c.layers {
                if s.layers >> l & 1 == 0 {
                    continue;
                }
                for (g, x) in grad[l * d..][..d].iter_mut().zip(&t.push()[l * d..][..d]) {
                    *g += x;
                }
                if self.round == 0 {
                    self.size[l] += norm(t.residual(l + 1, r));
                }
            }
            return Ok(false);
        }
        let used = Self::count(
            s,
            if self.judging {
                &self.held
            } else {
                &self.answered
            },
        );
        let mean = self.loss / used.max(1) as f32;
        self.loss = 0.0;
        self.at = 0;
        if self.judging {
            let (vecs, _, _, _) = split_state(&mut self.state, n);
            let mut len: f32 = 0.0;
            let mut layers: usize = 0;
            for l in 0..c.layers {
                if s.layers >> l & 1 == 0 {
                    continue;
                }
                len += subspace::dot(&vecs[l * d..][..d], &vecs[l * d..][..d]).sqrt()
                    / self.size[l];
                layers += 1;
            }
            let last = 63 - s.layers.leading_zeros() as usize;
            eprintln!(
                "slide probe: the {:?}'s row, {layers} MoE layers from {} to {last}: the answers' loss {:.3} to {:.3} in {STEPS} steps, vectors {:.2} of the residual each; held-out {} of {used} come back, their loss {:.3}",
                s.row,
                s.layers.trailing_zeros(),
                self.first,
                self.final_,
                len / layers.max(1) as f32,
                self.back,
                mean
            );
            self.setup += 1;
            if self.setup < self.setups.len() {
                self.start(t);
            }
            return Ok(false);
        }
        if self.round == 0 {
            self.first = mean;
            for x in self.size.iter_mut() {
                *x /= used.max(1) as f32;
            }
        }
        self.round += 1;
        self.final_ = mean;
        if self.round > STEPS {
            self.judging = true;
            return Ok(false);
        }
        let tt = self.round as f32;
        for l in 0..c.layers {
            if s.layers >> l & 1 == 0 {
                continue;
            }
            let size = self.size[l];
            let lr = REACH * size / (d as f32).sqrt();
            let (vecs, m, v, grad) = split_state(&mut self.state, n);
            {
                let x = &mut vecs[l * d..][..d];
                let ms = &mut m[l * d..][..d];
                let vs = &mut v[l * d..][..d];
                let gs = &grad[l * d..][..d];
                for (((xi, mi), vi), gi) in x.iter_mut().zip(ms).zip(vs).zip(gs) {
                    let g = *gi / used.max(1) as f32 + 2.0 * DECAY * *xi / (size * size);
                    *mi = 0.9 * *mi + 0.1 * g;
                    *vi = 0.999 * *vi + 0.001 * g * g;
                    *xi -= lr * (*mi / (1.0 - 0.9f32.powf(tt)))
                        / ((*vi / (1.0 - 0.999f32.powf(tt))).sqrt() + 1e-8);
                }
                let len = subspace::dot(x, x).sqrt();
                if len > FURTHEST * size {
                    for xi in x.iter_mut() {
                        *xi *= FURTHEST * size / len;
                    }
                }
            }
        }
        let (_, _, _, grad) = split_state(&mut self.state, n);
        grad.fill(0.0);
        Ok(false)
    }

    fn count(s: Setup, list: &[crate::lesson_examples::Owned]) -> usize {
        list.iter()
            .filter(|ex| Self::row(s, &ex.as_example()).is_some())
            .count()
    }
}

/// The four regions of the state buffer: vectors, first moment, second
/// moment, gradient.
fn split_state(
    state: &mut [f32],
    n: usize,
) -> (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) {
    let (a, rest) = state.split_at_mut(n);
    let (m, rest) = rest.split_at_mut(n);
    let (v, rest) = rest.split_at_mut(n);
    let (g, _) = rest.split_at_mut(n);
    (a, m, v, g)
}

fn norm(b: &[u16]) -> f32 {
    let mut s: f32 = 0.0;
    for x in b {
        let f = f32::from_bits((*x as u32) << 16);
        s += f * f;
    }
    s.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train_mode::Result as StepResult;

    /// A tiny trainer: only two layers carry the answer, but every layer's
    /// residual grows by a large unrelated amount, so a naive ranking fails.
    #[derive(Default)]
    struct Toy {
        nudge: Nudge,
        probe: crate::pocket_locate::Probe,
        calls: usize,
        residual: Vec<u16>,
        delta: Vec<f32>,
        push: Vec<f32>,
    }

    impl crate::pocket_pack::PackedTrainer for Toy {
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
            _seqs: &[crate::train_mode::Seq<'_>],
            _mode: Mode,
            _turn: crate::lesson_route::Turn,
            _out: &mut [StepResult],
        ) -> Result<(), ()> {
            Ok(())
        }
    }

    impl Trainer for Toy {
        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config {
                layers: 26,
                hidden: 4,
                moe: (0..26).map(|l| l % 2 == 0).collect(),
                ..crate::trainer::Config::default()
            }
        }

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

        fn set_nudge(&mut self, nudge: Nudge) {
            self.nudge = nudge;
        }

        fn delta(&mut self) -> &mut [f32] {
            &mut self.delta
        }

        fn step(
            &mut self,
            _ids: &[u32],
            _start: u32,
            _mode: Mode,
            _turn: Turn,
        ) -> Result<StepResult, ()> {
            self.calls += 1;
            Ok(StepResult {
                loss: -1.0,
                recalled: false,
            })
        }

        fn push(&self) -> &[f32] {
            &self.push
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

    /// Upstream's probe walk needs the real trainer; this one pins the setup
    /// windows and one pass over a toy.
    #[test]
    fn the_setups_cover_the_middle_moe_layers_and_windows() {
        let ids = [1u32, 2, 3, 4, 5, 6];
        let ex = Example {
            ids: &ids,
            start: 4,
            decide: 3,
            subject: 2,
            value: 4,
            ..Example::default()
        };
        let answered = [ex];
        let held = [ex];
        let mut t = Toy {
            residual: vec![0u16; 4],
            delta: vec![0f32; 26 * 4],
            push: vec![0f32; 26 * 4],
            ..Toy::default()
        };
        let mut p: Probe = Probe::new();
        p.begin(&mut t, &answered, &held);
        // MoE layers are the even ones 0..25. Mid takes 13..25: 6 layers.
        // Windows of three two apart over 13 MoE layers: 6 of them.
        assert_eq!(p.setups.len(), 7);
        assert_eq!(p.setups[0].layers.count_ones(), 6);
        assert_eq!(p.setups[1].layers.count_ones(), 3);
        assert_eq!(p.setups[6].layers.count_ones(), 3);
        assert_eq!(p.size.len(), 26);
        assert_eq!(p.state.len(), 4 * 26 * 4);
        let mut done = false;
        let mut passes = 0;
        while !done && passes < 1000 {
            done = p.step(&mut t, Acting::empty()).expect("a step");
            passes += 1;
        }
        assert!(done);
        assert!(t.calls > 0);
    }
}
