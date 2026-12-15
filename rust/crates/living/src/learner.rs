//! Living Weights' lessons: one learner for every family and backend.
//!
//! Partial port of `zig/src/living/learner.zig` (582 lines): the lesson phase,
//! step result and report types, and the `Learner` state. Its lesson flow
//! follows with the host seams.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::choice::Choice;
use crate::lesson_examples::{Owned, OwnedLesson};
use crate::lesson_route::Acting;
use crate::pocket::Buffers;
use crate::learn_shape::BLOCK;
use crate::lesson_examples::own;
use crate::trainer::Trainer;
use crate::whole::Method;

/// Steps between held-out checks.
///
/// Upstream: `learner.zig:40  const check_every`.
const CHECK_EVERY: usize = 20;

/// Fact answers whose gradients one Adam step takes together (a plain one
/// and a thinking one).
///
/// Upstream: `learner.zig:41  const per_step`.
const PER_STEP: u32 = 2;

/// Of a lesson's answers, its first join the replay, so every fact keeps
/// some.
///
/// Upstream: `learner.zig:36  const replay_each`.
const REPLAY_EACH: usize = 8;

/// Earlier lessons' answers a new lesson leaves as they are, the oldest
/// giving way.
///
/// Upstream: `learner.zig:35  const replay_cap`.
const REPLAY_CAP: usize = 256;

/// One example of a step: the fact's answer or one the lesson must leave as
/// it was, and whether Adam steps after it.
///
/// Upstream: `learner.zig:582  const Turn`.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub ex: Owned,
    pub fact: bool,
    pub last: bool,
}

/// What a routing prompt is to the lesson.
///
/// Upstream: `learner.zig:575  const Kind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Fact,
    Near,
    Swap,
    Other,
}

/// One prompt a router reads once: cut after its decision row.
///
/// Upstream: `learner.zig:579  const Asked`.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub ex: Owned,
    pub kind: Kind,
    pub full: Option<Owned>,
}

/// The lessons over a host: its trainer, the open lesson and the phases.
///
/// Upstream: `learner.zig:50  pub fn Learner(comptime H: type)`.
///
/// Partial: the open lesson and its owned copy, the probe and the edit state
/// follow with the host seams. The examples the owner keeps are owned, so no
/// lifetime runs through it.
#[derive(Debug)]
pub struct Learner<T: Trainer> {
    pub trainer: Option<T>,
    /// The open lesson, owned.
    pub lesson: OwnedLesson,
    /// The open edit's lesson, copied.
    pub owned: OwnedLesson,
    pub phase: Phase,
    /// This round's examples in order, Adam after each.
    pub plan: Vec<Turn>,
    /// The plan's next example.
    pub at: usize,
    /// The round's summed loss.
    pub loss: f32,
    /// Earlier lessons' questions, owned.
    pub replay: Vec<Owned>,
    /// [replay]: the lesson each came from.
    pub replay_of: Vec<u32>,
    /// Replay but the lessons of facts a newer one replaced.
    pub live: Vec<Owned>,
    /// [live]: the lesson each came from.
    pub live_of: Vec<u32>,
    /// The last lesson's questions, joining replay when the next begins.
    pub last: Vec<Owned>,
    /// The last lesson's number, which its neurons record.
    pub last_lesson: u32,
    /// Lessons begun so far.
    pub lessons: u32,
    /// The last lesson's rounds still in the weights.
    pub kept_rounds: u32,
    /// The last lesson opened the block now last in the change.
    pub opened: bool,
    /// Examples a new lesson has sketched or projected so far.
    pub built: usize,
    /// The new block's directions, as its examples are projected.
    pub choice: Option<Choice>,
    pub can_undo: bool,
    /// Rounds begun, which seeds each round's order.
    pub rounds: u64,
    /// Each prompt's earlier lessons acting on its reply.
    pub bits: HashMap<u64, Acting>,
    /// [kind][layers]: decision rows along the candidates.
    pub asks: Vec<Vec<Vec<f32>>>,
    /// The open lesson's router overlaps other prompts.
    pub topic: bool,
    /// Answers the open lesson acts on and must leave as they were.
    pub keeps: Vec<Owned>,
    /// The round's fact steps.
    pub done: u32,
    /// The lesson's answers, plain then thinking.
    pub answers: Vec<Owned>,
    /// Each prompt a router reads once.
    pub routing: Vec<Asked>,
    /// The prompts in `routing`.
    pub seen: HashSet<u64>,
    /// Lessons edit the weights: they act on every row, no router.
    pub whole: bool,
    /// Answers a check found moved, kept by the next solve too.
    pub extra: Vec<Owned>,
    /// What an edit keeps: keep, near, earlier lessons, others, extra.
    pub stay: [Vec<Owned>; 5],
    /// The open edit came back when its held questions were asked.
    pub edited: bool,
    /// How a whole lesson changes the model.
    pub method: Method,
    /// Every MoE layer's pocket of learned neurons.
    pub pockets: Buffers,
    /// The last lesson put neurons in the pocket.
    pub pocketed: bool,
    /// A lesson's lists as this learner reads them.
    pub plain: [Vec<Owned>; 4],
    /// The open edit's state.
    pub edits: crate::editor::Editor,
    /// The open probe's state.
    pub probe: crate::probe::Probe,
}

impl<T: Trainer> Default for Learner<T> {
    fn default() -> Learner<T> {
        Learner {
            trainer: None,
            lesson: OwnedLesson::default(),
            owned: OwnedLesson::default(),
            phase: Phase::Idle,
            plan: Vec::new(),
            at: 0,
            loss: 0.0,
            replay: Vec::new(),
            replay_of: Vec::new(),
            live: Vec::new(),
            live_of: Vec::new(),
            last: Vec::new(),
            last_lesson: 0,
            lessons: 0,
            kept_rounds: 0,
            opened: false,
            built: 0,
            choice: None,
            can_undo: false,
            rounds: 0,
            bits: HashMap::new(),
            asks: Vec::new(),
            topic: false,
            keeps: Vec::new(),
            done: 0,
            answers: Vec::new(),
            routing: Vec::new(),
            seen: HashSet::new(),
            whole: std::env::var_os("TF_SLIDE_ROUTED").is_none(),
            extra: Vec::new(),
            stay: std::array::from_fn(|_| Vec::new()),
            edited: false,
            method: crate::whole::method(),
            pockets: Buffers::default(),
            pocketed: false,
            plain: std::array::from_fn(|_| Vec::new()),
            edits: crate::editor::Editor::default(),
            probe: crate::probe::Probe::default(),
        }
    }
}

impl<T: Trainer> Learner<T> {
    /// A learner with no trainer yet.
    ///
    /// Upstream: `learner.zig:101  pub fn init`.
    pub fn new() -> Learner<T> {
        Learner::default()
    }

    /// The trainer, made the first time a lesson or audit needs it.
    ///
    /// Upstream: `learner.zig:191  pub fn ready`. The trainer's whole-mode
    /// mark follows with the routed path.
    ///
    /// # Errors
    /// The host's refusal.
    pub fn ready<H: crate::host::Host<Trainer = T>>(
        &mut self,
        host: &mut H,
    ) -> Result<(), <H as crate::pocket::PocketHost>::Error> {
        if self.trainer.is_some() {
            return Ok(());
        }
        let layers = host.layers();
        self.choice = Some(Choice::new(layers));
        self.trainer = Some(host.trainer()?);
        eprintln!("slide: the trainer is ready");
        self.asks = vec![vec![Vec::new(); layers]; 4];
        Ok(())
    }

    /// Rounds a lesson's end: its answers owned for the next replay, the
    /// last lesson's questions rotated into the replay, the counters
    /// advanced.
    ///
    /// Upstream: `learner.zig:524  fn settleLast`. The whole-mode settle
    /// follows with `whole.zig`.
    pub fn settle_last(&mut self, t: &mut T, answers: &[crate::lesson_examples::Example<'_>]) {
        let now: Vec<Owned> = own(answers).iter().map(Owned::from).collect();
        if self.opened && self.kept_rounds == 0 {
            let first = t.sites_first();
            t.clear_site_need(first / BLOCK);
            t.sites_close();
            t.attach();
        }
        self.opened = false;
        if self.kept_rounds > 0 {
            let each = self.last.len().min(REPLAY_EACH);
            let rotated: Vec<Owned> = self.last.drain(..each).collect();
            for ex in rotated {
                if self.replay.len() == REPLAY_CAP {
                    self.replay.remove(0);
                    self.replay_of.remove(0);
                }
                self.replay.push(ex);
                self.replay_of.push(self.last_lesson);
            }
        } else {
            self.last.clear();
        }
        self.last = now;
        self.last_lesson = self.lessons;
        self.lessons += 1;
        self.kept_rounds = 0;
    }

    /// Whether the held answers come back, the open lesson acting.
    ///
    /// Upstream: `learner.zig:508  pub fn recalled`.
    ///
    /// # Errors
    /// The trainer's refusal.
    pub fn recalled(&mut self, open: bool) -> Result<bool, T::Error> {
        let held = self.lesson.held.clone();
        self.recalls(&held, open)
    }

    /// Whether every one of `held` comes back, the open lesson acting when
    /// `open`.
    ///
    /// Upstream: `learner.zig:512  pub fn recalls`.
    ///
    /// # Errors
    /// The trainer's refusal.
    pub fn recalls(
        &mut self,
        held: &[Owned],
        open: bool,
    ) -> Result<bool, T::Error> {
        if held.is_empty() {
            return Ok(false);
        }
        for owned in held {
            let ex = owned.as_example();
            let bits = {
                let t = self.trainer.as_ref().expect("the trainer is ready");
                let mut bits = if self.whole {
                    self.kept_lessons(t)
                } else {
                    self.earlier(&ex)
                };
                if open {
                    bits.set(t.sites_first() / BLOCK);
                }
                bits
            };
            let got = {
                let t = self.trainer.as_mut().expect("the trainer is ready");
                t.step(
                    ex.ids,
                    ex.start,
                    crate::train_mode::Mode::Loss,
                    crate::lesson_route::Turn {
                        decide: ex.decide,
                        bits,
                        whole: self.whole,
                    },
                )?
            };
            if !got.recalled {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Every lesson kept before the open one, all acting (an in-place
    /// learner's lessons are part of the model).
    ///
    /// Upstream: `learner.zig:313  pub fn keptLessons`.
    pub fn kept_lessons(&self, t: &T) -> Acting {
        let mut bits = Acting::empty();
        let blocks = t.sites_rank() / BLOCK - self.opened as usize;
        for b in 0..blocks {
            bits.set(b);
        }
        bits
    }

    /// The lessons already kept that act on a reply to `ex`.
    ///
    /// Upstream: `learner.zig:288  fn earlier`.
    pub fn earlier(&self, ex: &crate::lesson_examples::Example<'_>) -> Acting {
        self.bits
            .get(&crate::lesson_examples::key(ex))
            .copied()
            .unwrap_or_default()
    }

    /// A pass of `ex` in `mode` (`acting`: the open lesson acts on its
    /// reply); its first reads which kept ones act.
    ///
    /// Upstream: `learner.zig:293  fn pass`.
    ///
    /// # Errors
    /// The trainer's refusal.
    pub fn pass(
        &mut self,
        t: &mut T,
        ex: &crate::lesson_examples::Example<'_>,
        mode: crate::train_mode::Mode,
        acting: bool,
    ) -> Result<f32, T::Error> {
        let k = crate::lesson_examples::key(ex);
        let known = self.bits.get(&k).copied();
        let mut bits = if self.whole {
            self.kept_lessons(t)
        } else {
            known.unwrap_or_default()
        };
        if acting {
            bits.set(t.sites_first() / BLOCK);
        }
        let got = t.step(
            ex.ids,
            ex.start,
            mode,
            crate::lesson_route::Turn {
                decide: ex.decide,
                bits,
                whole: self.whole,
            },
        )?;
        if !self.whole && known.is_none() {
            let rank = t.sites_rank() / BLOCK - self.opened as usize;
            let latched = crate::lesson_route::latched(t.score(), t.sites_needs(), rank);
            self.bits.insert(k, latched);
        }
        Ok(got.loss)
    }

    /// A prompt for the routers to read, cut after its decision row; each
    /// prompt once.
    ///
    /// Upstream: `learner.zig:324  fn routes`.
    pub fn routes(&mut self, ex: &crate::lesson_examples::Example<'_>, kind: Kind) {
        let k = crate::lesson_examples::key(ex);
        if !self.seen.insert(k) {
            return;
        }
        let cut = ex.decide as usize + 2;
        let routed = crate::lesson_examples::Example {
            ids: &ex.ids[..cut],
            start: ex.decide + 1,
            decide: ex.decide,
            ..crate::lesson_examples::Example::default()
        };
        self.routing.push(Asked {
            ex: Owned::from(&routed),
            kind,
            full: if kind == Kind::Near || kind == Kind::Other {
                Some(Owned::from(ex))
            } else {
                None
            },
        });
    }

    /// Layer by layer, a routing prompt's decision row along the candidates,
    /// as the last project pass left it.
    ///
    /// Upstream: `learner.zig:330  fn ask`.
    pub fn ask(&mut self, t: &T, r: &Asked) {
        let ex = r.ex.as_example();
        let at = ex.ids.len() - 1;
        let kind = r.kind as usize;
        for k in 0..self.asks[kind].len() {
            let projected = t.projected(k, at);
            let from = ex.decide as usize * crate::learn_shape::CANDIDATES;
            let row = &projected[from..][..crate::learn_shape::CANDIDATES];
            self.asks[kind][k].extend_from_slice(row);
        }
    }

    /// The round's shuffled steps: a plain and a thinking answer, then kept
    /// ones (four for an edit), then Adam.
    ///
    /// Upstream: `learner.zig:553  fn schedule`. The shuffle is a
    /// deterministic stand-in for Zig's seeded PRNG.
    pub fn schedule(&mut self, steps: u32) {
        self.rounds += 1;
        let mut seed = self.rounds;
        let mut below = move |n: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as usize) % n.max(1)
        };
        let train: Vec<crate::lesson_examples::Example<'_>> =
            self.lesson.train.iter().map(Owned::as_example).collect();
        let think_src: Vec<crate::lesson_examples::Example<'_>> = if !self.lesson.think.is_empty()
        {
            self.lesson.think.iter().map(Owned::as_example).collect()
        } else {
            self.lesson.train.iter().map(Owned::as_example).collect()
        };
        let keep_src: Vec<crate::lesson_examples::Example<'_>> =
            self.keeps.iter().map(Owned::as_example).collect();
        let mut plain = crate::lesson_examples::Deck::new(&[&train]);
        let mut think = crate::lesson_examples::Deck::new(&[&think_src]);
        let mut keeps = crate::lesson_examples::Deck::new(&[&keep_src]);
        self.plan.clear();
        // an edit reaches every answer
        let keeping: usize = if keeps.cards.is_empty() {
            0
        } else if self.whole {
            4
        } else {
            1
        };
        for _ in 0..steps {
            let ex = plain.draw(&mut below);
            self.plan.push(Turn {
                ex: Owned::from(&ex),
                fact: true,
                last: false,
            });
            let ex = think.draw(&mut below);
            self.plan.push(Turn {
                ex: Owned::from(&ex),
                fact: true,
                last: keeping == 0,
            });
            for j in 0..keeping {
                let ex = keeps.draw(&mut below);
                self.plan.push(Turn {
                    ex: Owned::from(&ex),
                    fact: false,
                    last: j + 1 == keeping,
                });
            }
        }
    }

    /// One planned step: a pass in gradient mode, or the last one in learn
    /// mode followed by Adam and a held-out check.
    ///
    /// Upstream: `learner.zig:476  fn stepOnce`.
    ///
    /// # Errors
    /// A non-finite loss, or the trainer's refusal.
    pub fn step_once(&mut self, t: &mut T) -> Result<Step, LessonError<T::Error>> {
        let turn = self.plan[self.at].clone();
        let mode = if turn.last {
            crate::train_mode::Mode::Learn
        } else {
            crate::train_mode::Mode::Grad
        };
        let loss = {
            let ex = turn.ex.as_example();
            self.pass(t, &ex, mode, true).map_err(LessonError::Trainer)?
        };
        if !loss.is_finite() {
            return Err(LessonError::NonfiniteStep);
        }
        self.at += 1;
        if turn.fact {
            self.loss += loss;
        }
        if turn.last {
            self.done += 1;
        }
        if !turn.last {
            return Ok(Step {
                done: false,
                changed: true,
                ..Default::default()
            });
        }
        let end = self.at == self.plan.len();
        let back = (self.done as usize % CHECK_EVERY == 0 || end)
            && self.recalled(true).map_err(LessonError::Trainer)?;
        if !back && !end {
            return Ok(Step {
                done: false,
                changed: true,
                ..Default::default()
            });
        }
        self.phase = Phase::Idle;
        self.kept_rounds += 1;
        Ok(Step {
            done: true,
            changed: true,
            report: Some(Report::Learned {
                recalled: back,
                steps: self.done,
                loss: self.loss / (self.done * PER_STEP).max(1) as f32,
                candidate: false,
            }),
            stale: false,
        })
    }

    /// A round's steps from the open block as it is now, which an undo comes
    /// back to.
    ///
    /// Upstream: `learner.zig:219  fn start`.
    ///
    /// # Errors
    /// The trainer's refusal while keeping its site block.
    pub fn start(&mut self, t: &mut T) -> Result<(), T::Error> {
        let steps = self
            .lesson
            .steps
            .clamp(1, crate::lesson_examples::MAX_STEPS);
        self.schedule(steps);
        t.sites_keep();
        self.can_undo = true;
        self.at = 0;
        self.done = 0;
        self.loss = 0.0;
        self.phase = Phase::Steps;
        Ok(())
    }

    /// Abandons the open lesson.
    ///
    /// Upstream: `learner.zig:230  pub fn abort`.
    pub fn abort(&mut self) {
        self.phase = Phase::Idle;
    }
}

/// A lesson's phases.
///
/// Upstream: `learner.zig:46  const Phase`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Build,
    Steps,
    Undo,
    Reroute,
    Drop,
    Save,
    Edit,
    Again,
    Probe,
    Pocket,
    Retire,
    Shrink,
}

/// Why a lesson step failed.
///
/// Upstream: `learner.zig`'s error set.
#[derive(Debug)]
pub enum LessonError<E> {
    /// A step's loss was not finite.
    NonfiniteStep,
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for LessonError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LessonError::NonfiniteStep => f.write_str("nonfinite step"),
            LessonError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for LessonError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LessonError::Trainer(e) => Some(e),
            LessonError::NonfiniteStep => None,
        }
    }
}

/// What a finished lesson reports.
///
/// Upstream: `learner.zig:41  pub const Report`.
#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    /// The lesson was learned (or its neurons fitted).
    Learned {
        recalled: bool,
        steps: u32,
        loss: f32,
        candidate: bool,
    },
    /// Why it did not.
    Failed(String),
}

/// One learner step.
///
/// Upstream: `learner.zig:43  pub const Step`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    pub done: bool,
    pub changed: bool,
    pub report: Option<Report>,
    /// The put-back is in memory but not on the device (see the API).
    pub stale: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the defaults and the report.
    #[test]
    fn the_step_defaults_and_reports() {
        let idle = Step::default();
        assert!(!idle.done && !idle.changed && idle.report.is_none() && !idle.stale);
        assert_eq!(Phase::default(), Phase::Idle);
        let learned = Report::Learned {
            recalled: true,
            steps: 3,
            loss: 0.25,
            candidate: false,
        };
        let step = Step {
            done: true,
            report: Some(learned.clone()),
            ..Step::default()
        };
        assert_eq!(step.report, Some(learned));
        assert_eq!(
            Report::Failed("no key".to_string()),
            Report::Failed("no key".to_string())
        );
    }

    /// Upstream has no walk; this one pins the learner's defaults and abort.
    #[test]
    fn a_learner_starts_idle_and_aborts() {
        struct Never {
            probe: crate::pocket_locate::Probe,
        }
        impl crate::pocket_pack::PackedTrainer for Never {
            type Error = ();

            fn packs(&self) -> bool {
                false
            }

            fn span_count(&self) -> usize {
                0
            }

            fn pack(&self) -> usize {
                0
            }

            fn pass(
                &mut self,
                _: &[crate::train_mode::Seq<'_>],
                _: crate::train_mode::Mode,
                _: crate::lesson_route::Turn,
                _: &mut [crate::train_mode::Result],
            ) -> Result<(), ()> {
                Ok(())
            }
        }
        impl crate::trainer::Trainer for Never {
            fn normed(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn pass_spans(&self) -> &[crate::train_mode::Span] {
                &[]
            }
            fn prefixes_most(&self) -> usize {
                0
            }
            fn prefix_slots(&mut self, _: u32) -> Result<(), ()> {
                Ok(())
            }
            fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
                &mut self.probe
            }
            fn causal_logit(
                &mut self,
                _: &crate::lesson_examples::Example<'_>,
                _: Option<usize>,
                _: usize,
            ) -> Result<f32, ()> {
                Ok(0.0)
            }
            fn config(&self) -> crate::trainer::Config {
                crate::trainer::Config::default()
            }
            fn set_nudge(&mut self, _: crate::train_mode::Nudge) {}
            fn delta(&mut self) -> &mut [f32] {
                &mut []
            }
            fn push(&self) -> &[f32] {
                &[]
            }
            fn step(
                &mut self,
                _: &[u32],
                _: u32,
                _: crate::train_mode::Mode,
                _: crate::lesson_route::Turn,
            ) -> Result<crate::train_mode::Result, ()> {
                Ok(crate::train_mode::Result::default())
            }
            fn residual(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn key(&self, _: usize, _: usize) -> &[u16] {
                &[]
            }
            fn sites_first(&self) -> usize {
                0
            }
            fn sites_cap(&self) -> usize {
                0
            }
            fn site(&mut self, _: usize) -> crate::editor::Site<'_> {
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

            fn clear_site_need(&mut self, _block: usize) {}

            fn sites_close(&mut self) {}
            fn tap_rows(
                &mut self,
                _: &[u32],
                _: usize,
                _: &[u32],
                _: &[usize],
                _: &mut [u16],
            ) -> Result<(), ()> {
                Ok(())
            }
        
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
}
        let mut l: Learner<Never> = Learner::new();
        // the Never trainer is only a type witness
        let _ = Never {
            probe: crate::pocket_locate::Probe::default(),
        };
        assert_eq!(l.phase, Phase::Idle);
        assert!(l.trainer.is_none());
        assert!(l.pockets.hidden == 0);
        l.phase = Phase::Steps;
        l.abort();
        assert_eq!(l.phase, Phase::Idle);
    }

    struct Quiet {
        probe: crate::pocket_locate::Probe,
        projected: Vec<f32>,
    }
    impl crate::pocket_pack::PackedTrainer for Quiet {
        type Error = ();
        fn packs(&self) -> bool {
            false
        }
        fn span_count(&self) -> usize {
            0
        }
        fn pack(&self) -> usize {
            0
        }
        fn pass(
            &mut self,
            _: &[crate::train_mode::Seq<'_>],
            _: crate::train_mode::Mode,
            _: crate::lesson_route::Turn,
            _: &mut [crate::train_mode::Result],
        ) -> Result<(), ()> {
            Ok(())
        }
    }
    impl Trainer for Quiet {
        fn normed(&self, _: usize, _: usize) -> &[u16] {
            &[]
        }
        fn pass_spans(&self) -> &[crate::train_mode::Span] {
            &[]
        }
        fn prefixes_most(&self) -> usize {
            0
        }
        fn prefix_slots(&mut self, _: u32) -> Result<(), ()> {
            Ok(())
        }
        fn probe(&mut self) -> &mut crate::pocket_locate::Probe {
            &mut self.probe
        }
        fn causal_logit(
            &mut self,
            _: &crate::lesson_examples::Example<'_>,
            _: Option<usize>,
            _: usize,
        ) -> Result<f32, ()> {
            Ok(0.0)
        }
        fn config(&self) -> crate::trainer::Config {
            crate::trainer::Config::default()
        }
        fn set_nudge(&mut self, _: crate::train_mode::Nudge) {}
        fn delta(&mut self) -> &mut [f32] {
            &mut []
        }
        fn push(&self) -> &[f32] {
            &[]
        }
        fn step(
            &mut self,
            _: &[u32],
            _: u32,
            _: crate::train_mode::Mode,
            _: crate::lesson_route::Turn,
        ) -> Result<crate::train_mode::Result, ()> {
            Ok(crate::train_mode::Result::default())
        }
        fn residual(&self, _: usize, _: usize) -> &[u16] {
            &[]
        }
        fn key(&self, _: usize, _: usize) -> &[u16] {
            &[]
        }
        fn sites_first(&self) -> usize {
            0
        }
        fn sites_cap(&self) -> usize {
            0
        }
        fn site(&mut self, _: usize) -> crate::editor::Site<'_> {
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

        fn clear_site_need(&mut self, _block: usize) {}
        fn sites_close(&mut self) {}
        fn tap_rows(
            &mut self,
            _: &[u32],
            _: usize,
            _: &[u32],
            _: &[usize],
            _: &mut [u16],
        ) -> Result<(), ()> {
            Ok(())
        }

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
            &self.projected
        }
    }

    /// A planned round steps through its turns and settles at the end.
    #[test]
    fn the_planned_steps_run() {
        let ids = [1u32, 2];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            ..Default::default()
        };
        let mut l: Learner<Quiet> = Learner::new();
        l.trainer = Some(Quiet {
            probe: crate::pocket_locate::Probe::default(),
            projected: Vec::new(),
        });
        l.plan = vec![
            Turn {
                ex: Owned::from(&ex),
                fact: true,
                last: false,
            },
            Turn {
                ex: Owned::from(&ex),
                fact: true,
                last: true,
            },
        ];
        let mut t = Quiet {
            probe: crate::pocket_locate::Probe::default(),
            projected: Vec::new(),
        };
        let step = l.step_once(&mut t).expect("a step");
        assert!(!step.done);
        let step = l.step_once(&mut t).expect("a step");
        assert!(step.done);
        assert_eq!(l.phase, Phase::Idle);
        assert_eq!(l.kept_rounds, 1);
        assert_eq!(l.done, 1);
        match step.report {
            Some(Report::Learned { steps, recalled, .. }) => {
                assert_eq!(steps, 1);
                assert!(!recalled);
            }
            other => panic!("unexpected report {other:?}"),
        }
    }

    /// A round plans two fact steps and four kept ones per step in whole mode.
    #[test]
    fn the_round_is_scheduled() {
        let a = [1u32, 2];
        let b = [3u32, 4];
        let c = [5u32, 6];
        fn ex(ids: &[u32]) -> crate::lesson_examples::Example<'_> {
            crate::lesson_examples::Example {
                ids,
                ..Default::default()
            }
        }
        let mut l: Learner<Quiet> = Learner::new();
        l.lesson.train = vec![Owned::from(&ex(&a)), Owned::from(&ex(&b))];
        l.lesson.think = vec![Owned::from(&ex(&b))];
        l.keeps = vec![Owned::from(&ex(&c))];
        l.whole = true;
        l.lesson.steps = 2;
        l.schedule(2);
        assert_eq!(l.plan.len(), 12);
        assert_eq!(l.plan.iter().filter(|t| !t.fact).count(), 8);
        assert_eq!(l.plan.iter().filter(|t| t.last).count(), 2);
        assert!(
            l.plan
                .iter()
                .filter(|t| !t.fact)
                .all(|t| t.ex.ids == c)
        );
        let mut t = Quiet {
            probe: crate::pocket_locate::Probe::default(),
            projected: Vec::new(),
        };
        l.start(&mut t).expect("started");
        assert_eq!(l.phase, Phase::Steps);
        assert!(l.can_undo);
        assert_eq!(l.plan.len(), 12);
    }

    /// A routed pass reads its bits and a prompt is routed once.
    #[test]
    fn the_router_pass_and_routing_rows() {
        let mut l: Learner<Quiet> = Learner::new();
        l.asks = vec![vec![Vec::new(); 1]; 4];
        let mut t = Quiet {
            probe: crate::pocket_locate::Probe::default(),
            projected: vec![0.0; crate::learn_shape::CANDIDATES * 4],
        };
        let ids = [1u32, 2, 3];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            start: 2,
            decide: 1,
            ..Default::default()
        };
        assert_eq!(l.kept_lessons(&t), Acting::empty());
        assert_eq!(l.earlier(&ex), Acting::empty());
        assert_eq!(
            l.pass(&mut t, &ex, crate::train_mode::Mode::Loss, true)
                .expect("a pass"),
            0.0
        );
        l.routes(&ex, Kind::Fact);
        l.routes(&ex, Kind::Fact);
        assert_eq!(l.routing.len(), 1);
        assert_eq!(l.routing[0].kind, Kind::Fact);
        let r = l.routing[0].clone();
        l.ask(&t, &r);
        assert_eq!(l.asks[0][0].len(), crate::learn_shape::CANDIDATES);
    }

    /// The replay rotates a lesson's first answers in and drops the oldest.
    #[test]
    fn the_replay_rotates_and_caps() {
        let ids = [1u32, 2, 3];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            ..Default::default()
        };
        let mut t = Quiet {
            probe: crate::pocket_locate::Probe::default(),
            projected: Vec::new(),
        };
        let mut l: Learner<Quiet> = Learner::new();
        l.last = (0..10)
            .map(|_| crate::lesson_examples::Owned::from(&ex))
            .collect();
        l.last_lesson = 5;
        l.lessons = 2;
        l.kept_rounds = 1;
        l.settle_last(&mut t, &[ex]);
        assert_eq!(l.replay.len(), 8);
        assert_eq!(l.replay_of, [5; 8]);
        assert_eq!(l.last.len(), 1);
        assert_eq!(l.last_lesson, 2);
        assert_eq!(l.lessons, 3);
        assert_eq!(l.kept_rounds, 0);
        // the next settlement without kept rounds drops them instead
        l.settle_last(&mut t, &[ex]);
        assert_eq!(l.replay.len(), 8);
    }
}
