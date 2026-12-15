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
    /// The trainer type the flow drives.
    _trainer: std::marker::PhantomData<T>,
    /// The open edit's state.
    pub edits: crate::editor::Editor,
    /// The open probe's state.
    pub probe: crate::probe::Probe,
}

impl<T: Trainer> Default for Learner<T> {
    fn default() -> Learner<T> {
        Learner {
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
            _trainer: std::marker::PhantomData,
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
            t.set_site_need(first / BLOCK, 0.0);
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
    pub fn recalled(&mut self, t: &mut T, open: bool) -> Result<bool, T::Error> {
        let held = self.lesson.held.clone();
        self.recalls(t, &held, open)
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
        t: &mut T,
        held: &[Owned],
        open: bool,
    ) -> Result<bool, T::Error> {
        if held.is_empty() {
            return Ok(false);
        }
        for owned in held {
            let ex = owned.as_example();
            let bits = {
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
            let got = t.step(
                ex.ids,
                ex.start,
                crate::train_mode::Mode::Loss,
                crate::lesson_route::Turn {
                    decide: ex.decide,
                    bits,
                    whole: self.whole,
                },
            )?;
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

    /// One project/sketch pass for an example.
    fn sketch(
        &mut self,
        t: &mut T,
        ex: &crate::lesson_examples::Example<'_>,
        mode: crate::train_mode::Mode,
    ) -> Result<Step, T::Error> {
        self.pass(t, ex, mode, false)?;
        Ok(Step {
            done: false,
            ..Default::default()
        })
    }

    /// Layer k's decision rows of the prompts of kinds `of`, one after
    /// another.
    fn join(&self, of: &[Kind], k: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for kind in of {
            out.extend_from_slice(&self.asks[*kind as usize][k]);
        }
        out
    }

    /// A router fitted on the prompts of kinds `pos` against those of kinds
    /// `neg`, layer by layer.
    fn fit_with(&self, pos: &[Kind], neg: &[Kind]) -> Result<crate::router::Fit, crate::router::RouterError> {
        let layers = self.asks.first().map(|x| x.len()).unwrap_or(0);
        let facts: Vec<Vec<f32>> = (0..layers).map(|k| self.join(pos, k)).collect();
        let steady: Vec<Vec<f32>> = (0..layers).map(|k| self.join(neg, k)).collect();
        let fact_refs: Vec<&[f32]> = facts.iter().map(|v| v.as_slice()).collect();
        let steady_refs: Vec<&[f32]> = steady.iter().map(|v| v.as_slice()).collect();
        crate::router::fit(&fact_refs, &steady_refs)
    }

    /// Where routing prompt `r` sits among the decision rows of its kind.
    fn order(&self, r: &Asked) -> usize {
        let mut i = 0;
        for x in &self.routing {
            if x.ex.ids == r.ex.ids {
                return i;
            }
            if x.kind == r.kind {
                i += 1;
            }
        }
        unreachable!("a routing prompt is in its list")
    }

    /// One example at a time: sketched, projected, routing rows copied; then
    /// the block chosen, its router fitted.
    ///
    /// Upstream: `learner.zig:335  fn buildOnce`.
    ///
    /// # Errors
    /// The trainer's refusal, or the choice's or the router's.
    pub fn build_once(&mut self, t: &mut T) -> Result<Step, BuildError<T::Error>> {
        let layers = t.config().layers;
        // an edit of the weights also keeps the questions about others, and
        // reads every wording of the fact's
        let stay_src: [Vec<Owned>; 4] = [
            self.lesson.keep.clone(),
            self.lesson.near.clone(),
            self.replay.clone(),
            self.lesson.unasked.clone(),
        ];
        let fact_src: [Vec<Owned>; 2] = [self.answers.clone(), self.lesson.asked.clone()];
        let stay_views: Vec<Vec<crate::lesson_examples::Example<'_>>> = stay_src
            .iter()
            .map(|xs| xs.iter().map(Owned::as_example).collect())
            .collect();
        let fact_views: Vec<Vec<crate::lesson_examples::Example<'_>>> = fact_src
            .iter()
            .map(|xs| xs.iter().map(Owned::as_example).collect())
            .collect();
        let stay_all: Vec<&[crate::lesson_examples::Example<'_>]> =
            stay_views.iter().map(|v| v.as_slice()).collect();
        let fact_all: Vec<&[crate::lesson_examples::Example<'_>]> =
            fact_views.iter().map(|v| v.as_slice()).collect();
        let stay: &[&[crate::lesson_examples::Example<'_>]] = if self.whole {
            &stay_all
        } else {
            &stay_all[..3]
        };
        let facts: &[&[crate::lesson_examples::Example<'_>]] = if self.whole {
            &fact_all
        } else {
            &fact_all[..1]
        };
        let steady = crate::lesson_examples::total(stay);
        let nfacts = crate::lesson_examples::total(facts);
        let asked = self.routing.clone();
        let mut i = self.built;
        self.built += 1;
        if i < steady {
            let ex = crate::lesson_examples::pick(stay, i);
            return self
                .sketch(t, &ex, crate::train_mode::Mode::Avoid)
                .map_err(BuildError::Trainer);
        }
        i -= steady;
        if i < nfacts {
            let ex = crate::lesson_examples::pick(facts, i);
            return self
                .sketch(t, &ex, crate::train_mode::Mode::Seek)
                .map_err(BuildError::Trainer);
        }
        i -= nfacts;
        if i == 0 {
            t.sites_frame();
            self.choice.as_mut().expect("a choice").reset();
        }
        if i < steady {
            let ex = crate::lesson_examples::pick(stay, i);
            self.pass(t, &ex, crate::train_mode::Mode::Project, false)
                .map_err(BuildError::Trainer)?;
            let rows: Vec<Vec<f32>> = (0..layers)
                .map(|k| t.projected(k, ex.ids.len() - 1).to_vec())
                .collect();
            let c = self.choice.as_mut().expect("a choice");
            for (k, row) in rows.iter().enumerate() {
                c.add(k, row, false, ex.start as usize - 1);
            }
            return Ok(Step {
                done: false,
                ..Default::default()
            });
        }
        i -= steady;
        if i < nfacts {
            let ex = crate::lesson_examples::pick(facts, i);
            self.pass(t, &ex, crate::train_mode::Mode::Project, false)
                .map_err(BuildError::Trainer)?;
            let c = self.choice.as_mut().expect("a choice");
            for k in 0..layers {
                let rows = t.projected(k, ex.ids.len() - 1);
                // a weight edit: the question's rows, evenly; a routed
                // block: the answer, its first row heavily
                if self.whole {
                    c.add(k, &rows[..(ex.decide as usize + 1) * crate::learn_shape::CANDIDATES], true, usize::MAX);
                } else {
                    c.add(k, &rows[(ex.start as usize - 1) * crate::learn_shape::CANDIDATES..], true, 0);
                }
            }
            return Ok(Step {
                done: false,
                ..Default::default()
            });
        }
        i -= nfacts;
        if i < asked.len() {
            let r = asked[i].clone();
            let ex = r.ex.as_example();
            self.pass(t, &ex, crate::train_mode::Mode::Project, false)
                .map_err(BuildError::Trainer)?;
            self.ask(t, &r);
            return Ok(Step {
                done: false,
                ..Default::default()
            });
        }
        self.choice.as_mut().expect("a choice")
            .choose()
            .map_err(BuildError::Subspace)?;
        let coef = self.choice.as_ref().expect("a choice").coef.clone();
        t.sites_open(&coef).map_err(BuildError::Trainer)?;
        self.opened = true;
        if !self.whole {
            self.route(t)?;
        }
        t.attach();
        self.start(t).map_err(BuildError::Trainer)?;
        Ok(Step {
            done: false,
            ..Default::default()
        })
    }

    /// The open block's router: if facts don't stand apart it acts on what
    /// most clear, learning to leave the rest.
    ///
    /// Upstream: `learner.zig:378  fn route`.
    ///
    /// # Errors
    /// The router's refusal.
    pub fn route(&mut self, t: &mut T) -> Result<(), BuildError<T::Error>> {
        let fit = self
            .fit_with(&[Kind::Fact], &[Kind::Near, Kind::Swap, Kind::Other])
            .map_err(BuildError::Router)?;
        let layers = fit.weight.len();
        for k in 0..layers {
            t.sites_aim(
                k,
                &fit.dir[k * crate::learn_shape::CANDIDATES..][..crate::learn_shape::CANDIDATES],
                fit.weight[k],
                fit.mean[k],
            );
        }
        let block = t.sites_first() / BLOCK;
        t.set_site_need(block, if fit.reads > 0 { fit.need.max(1e-3) } else { 0.0 });
        self.topic = !fit.apart();
        let mut kept = 0;
        let mut unanswered = 0;
        if self.topic {
            for r in self.routing.clone() {
                if r.kind == Kind::Fact {
                    continue;
                }
                let rows = &self.asks[r.kind as usize];
                let at = self.order(&r);
                let parts: Vec<&[f32]> = rows.iter().map(|x| x.as_slice()).collect();
                if fit.score(&parts, at) < fit.need {
                    continue;
                }
                let Some(full) = &r.full else {
                    unanswered += 1;
                    continue;
                };
                self.keeps.push(full.clone());
                kept += 1;
            }
        }
        eprintln!(
            "slide: lesson {}'s router reads {} layers and acts on a reply that scores {:.2} there: of its fact's questions left out of the fit, most scored at least {:.2} (the oddest {:.2}); of the other prompts, at most {:.2}{}",
            block + 1,
            fit.reads,
            fit.need,
            fit.fact_low,
            fit.fact_least,
            fit.steady_high,
            if fit.apart() { "" } else { " (they overlap)" }
        );
        if self.topic {
            eprintln!(
                "slide: it also takes {kept} answered prompts, which it learns to leave as they were, and {unanswered} questions it has no answer for"
            );
        }
        Ok(())
    }

    /// Starts a lesson's round.
    ///
    /// Upstream: `learner.zig:154  pub fn begin`.
    ///
    /// # Errors
    /// A correction on a host that cannot place, a reroute or continuation with nothing open, a
    /// full learned change, an unreadable example, or the trainer's refusal.
    pub fn begin<H>(
        &mut self,
        t: &mut T,
        host: &mut H,
        family: &crate::family::Family,
        lesson: crate::lesson_examples::Lesson<'_>,
    ) -> Result<(), BeginError<<H as crate::pocket::PocketHost>::Error>>
    where
        T: crate::pocket::LessonTrainer,
        H: crate::host::Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        debug_assert_eq!(self.phase, Phase::Idle);
        if lesson.save {
            crate::whole::heal_live(self, host, family).map_err(BeginError::Heal)?;
        } else {
            crate::whole::heal(self, host, family).map_err(BeginError::Heal)?;
        }
        if !lesson.against.is_empty() && !(self.whole && self.method == Method::Pocket) {
            return Err(BeginError::CorrectionsUnsupported);
        }
        self.lesson = OwnedLesson::from(&lesson);
        if lesson.shrink != crate::lesson_examples::Shrink::None {
            self.phase = Phase::Shrink;
            return Ok(());
        }
        if lesson.undo {
            self.phase = Phase::Undo;
            return Ok(());
        }
        if lesson.save {
            self.phase = Phase::Save;
            return Ok(());
        }
        if lesson.drop {
            self.phase = Phase::Drop;
            return Ok(());
        }
        if lesson.reroute {
            if !self.opened && !self.pocketed {
                return Err(BeginError::NothingToRoute);
            }
            self.built = 0;
            self.phase = Phase::Reroute;
            return Ok(());
        }
        if !lesson.retire.is_empty() || lesson.unretire || !lesson.forget.is_empty() || lesson.unforget
        {
            self.phase = Phase::Retire;
            return Ok(());
        }
        if lesson.train.is_empty() {
            return Ok(());
        }
        let taps = <T as crate::trainer::Trainer>::TAP_ROWS;
        let conversations = taps && self.whole && self.method == Method::Pocket;
        let kept = crate::lesson_examples::readable(self.lesson.borrow(), conversations, host.max_rows())
            .map_err(BeginError::Readable)?;
        self.lesson = OwnedLesson::from(&kept);
        if self.lesson.more {
            if self.whole {
                crate::whole::more(self).map_err(|_| BeginError::NothingToContinue)?;
                return Ok(());
            }
            if !self.opened {
                return Err(BeginError::NothingToContinue);
            }
            self.start(t).map_err(BeginError::Host)?;
            return Ok(());
        }
        let train = self.lesson.train.clone();
        self.settle_last(t, &train.iter().map(Owned::as_example).collect::<Vec<_>>());
        {
            let rank = t.sites_rank();
            if rank + crate::learn_shape::BLOCK > crate::learn_shape::MAX_RANK {
                return Err(BeginError::LearnedChangeFull);
            }
            t.sites_clear();
            t.set_sketched(0);
        }
        self.built = 0;
        self.bits.clear();
        self.seen.clear();
        self.routing.clear();
        for side in &mut self.asks {
            for rows in side {
                rows.clear();
            }
        }
        self.keeps.clear();
        self.topic = false;
        if self.whole {
            let lesson = self.lesson.clone();
            return crate::whole::begin(self, &lesson, t, host, family).map_err(BeginError::Whole);
        }
        self.answers.clear();
        self.answers.extend_from_slice(&self.lesson.train);
        self.answers.extend_from_slice(&self.lesson.think);
        self.phase = Phase::Build;
        let mut routed: Vec<(Owned, Kind)> = Vec::new();
        for xs in [&self.lesson.train, &self.lesson.think, &self.lesson.held, &self.lesson.asked] {
            for ex in xs {
                routed.push((ex.clone(), Kind::Fact));
            }
        }
        for ex in &self.lesson.near {
            routed.push((ex.clone(), Kind::Near));
        }
        for ex in &self.lesson.unasked {
            routed.push((ex.clone(), Kind::Swap));
        }
        for xs in [&self.lesson.keep, &self.replay] {
            for ex in xs {
                routed.push((ex.clone(), Kind::Other));
            }
        }
        for (ex, kind) in routed {
            let ex = ex.as_example();
            self.routes(&ex, kind);
        }
        Ok(())
    }

    /// A taken question: a topic lesson keeps its answer for the next round;
    /// a strict one refits its router without it.
    ///
    /// Upstream: `learner.zig:415  fn rerouteOnce`.
    ///
    /// # Errors
    /// The whole reroute's, the trainer's or the router's.
    pub fn reroute_once<H>(
        &mut self,
        t: &mut T,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<Step, AdvanceError<<T as crate::pocket_pack::PackedTrainer>::Error>>
    where
        H: crate::host::Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        if self.whole {
            return crate::whole::reroute(self, t, host, family).map_err(AdvanceError::Reroute);
        }
        if self.topic {
            for ex in &self.lesson.kept {
                self.keeps.push(ex.clone());
            }
            self.phase = Phase::Idle;
            return Ok(Step {
                done: true,
                ..Default::default()
            });
        }
        if self.built < self.lesson.unasked.len() {
            let ex = self.lesson.unasked[self.built].clone();
            self.built += 1;
            let routed = crate::lesson_examples::Example {
                ids: &ex.ids[..ex.decide as usize + 2],
                start: ex.decide + 1,
                decide: ex.decide,
                ..Default::default()
            };
            self.pass(t, &routed, crate::train_mode::Mode::Project, false)
                .map_err(AdvanceError::Host)?;
            let r = Asked {
                ex: Owned::from(&routed),
                kind: Kind::Swap,
                full: None,
            };
            self.ask(t, &r);
            return Ok(Step {
                done: false,
                ..Default::default()
            });
        }
        self.phase = Phase::Idle;
        self.route(t).map_err(AdvanceError::Build)?;
        t.attach();
        Ok(Step {
            done: true,
            changed: true,
            ..Default::default()
        })
    }

    /// The save phase: the whole lesson into the model's shards, or the
    /// routed blocks beside them.
    ///
    /// Upstream: `learner_save.zig:9  pub fn once`.
    ///
    /// # Errors
    /// The save's, the fold's, or the host's refusal.
    pub fn save_once<H>(
        &mut self,
        t: &mut T,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<Step, AdvanceError<<T as crate::pocket_pack::PackedTrainer>::Error>>
    where
        H: crate::host::Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
    {
        self.phase = Phase::Idle;
        if self.whole {
            if !crate::whole::save(self, t, host, family).map_err(AdvanceError::Save)? {
                crate::whole::fold_open(self, t, host).map_err(AdvanceError::Fold)?;
            }
            return Ok(Step {
                done: true,
                changed: true,
                ..Default::default()
            });
        }
        let ranks = {
            let base = t.sites_rank();
            if self.opened && self.kept_rounds == 0 {
                base - crate::learn_shape::BLOCK
            } else {
                base
            }
        };
        if ranks == 0 {
            return Ok(Step {
                done: true,
                ..Default::default()
            });
        }
        let bytes = host.write(t, ranks).map_err(AdvanceError::Host)?;
        eprintln!(
            "slide: {} lessons beside the model's shards, a file each with its router: {bytes} bytes written",
            ranks / crate::learn_shape::BLOCK
        );
        Ok(Step {
            done: true,
            ..Default::default()
        })
    }

    /// The step after a failure: the site block restored, an unkept pocket
    /// taken out, a save marked uncertain, and the failure reported.
    ///
    /// Upstream: `learner_failure.zig:5  pub fn failed`.
    fn failed<H>(
        l: &mut Learner<T>,
        t: &mut T,
        host: &mut H,
        family: &crate::family::Family,
        operation: Phase,
        e: &AdvanceError<<T as crate::pocket_pack::PackedTrainer>::Error>,
    ) -> Step
    where
        T: Trainer,
        H: crate::host::Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
        <T as crate::pocket_pack::PackedTrainer>::Error: fmt::Display,
    {
        if operation == Phase::Steps {
            t.sites_restore();
        }
        let mut stale = false;
        if l.whole
            && l.pocketed
            && operation != Phase::Retire
            && operation != Phase::Save
            && l.pockets.undo(host, family).is_err()
        {
            stale = true;
        }
        if operation == Phase::Save && l.method == Method::Pocket {
            l.pockets.save_pending = true;
        }
        l.phase = Phase::Idle;
        Step {
            done: true,
            changed: true,
            stale,
            report: Some(Report::Failed(format!("{e}"))),
        }
    }

    /// One step of the open lesson, a failure reported rather than raised.
    ///
    /// Upstream: `learner.zig:236  pub fn step`.
    pub fn step<H>(&mut self, t: &mut T, host: &mut H, family: &crate::family::Family) -> Step
    where
        T: crate::pocket::LessonTrainer,
        H: crate::host::Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
        <T as crate::pocket_pack::PackedTrainer>::Error:
            From<crate::pocket_shrink::Error> + fmt::Display,
    {
        let operation = self.phase;
        let mut s = match self.advance(t, host, family) {
            Ok(s) => s,
            Err(e) => Self::failed(self, t, host, family, operation, &e),
        };
        s.stale = s.stale || crate::whole::stale(self);
        s
    }

    /// One phase's unit.
    ///
    /// Upstream: `learner.zig:246  fn advance`.
    ///
    /// # Errors
    /// Whatever the phase's unit refuses.
    pub fn advance<H>(
        &mut self,
        t: &mut T,
        host: &mut H,
        family: &crate::family::Family,
    ) -> Result<Step, AdvanceError<<T as crate::pocket_pack::PackedTrainer>::Error>>
    where
        T: crate::pocket::LessonTrainer,
        H: crate::host::Host<Trainer = T>
            + crate::pocket::PocketHost<Error = <T as crate::pocket_pack::PackedTrainer>::Error>,
        <T as crate::pocket_pack::PackedTrainer>::Error:
            From<crate::pocket_shrink::Error> + fmt::Display,
    {
        match self.phase {
            Phase::Idle => Ok(Step {
                done: true,
                ..Default::default()
            }),
            Phase::Undo => {
                self.phase = Phase::Idle;
                if self.whole && crate::whole::undo(self, host, family).map_err(AdvanceError::Restore)? {
                    return Ok(Step {
                        done: true,
                        changed: true,
                        ..Default::default()
                    });
                }
                if !self.can_undo {
                    return Ok(Step {
                        done: true,
                        ..Default::default()
                    });
                }
                t.sites_restore();
                self.can_undo = false;
                self.kept_rounds = self.kept_rounds.saturating_sub(1);
                Ok(Step {
                    done: true,
                    changed: true,
                    ..Default::default()
                })
            }
            Phase::Build => self.build_once(t).map_err(AdvanceError::Build),
            Phase::Steps => self.step_once(t).map_err(AdvanceError::Lesson),
            Phase::Reroute => self.reroute_once(t, host, family),
            Phase::Drop => {
                self.phase = Phase::Idle;
                if self.whole && crate::whole::undo(self, host, family).map_err(AdvanceError::Restore)? {
                    return Ok(Step {
                        done: true,
                        changed: true,
                        ..Default::default()
                    });
                }
                if !self.opened {
                    return Ok(Step {
                        done: true,
                        ..Default::default()
                    });
                }
                self.kept_rounds = 0;
                self.settle_last(t, &[]);
                Ok(Step {
                    done: true,
                    changed: true,
                    ..Default::default()
                })
            }
            Phase::Save => self.save_once(t, host, family),
            Phase::Shrink => {
                self.phase = Phase::Idle;
                crate::whole::shrink(self, host, family).map_err(AdvanceError::Host)
            }
            Phase::Retire => {
                self.phase = Phase::Idle;
                let lesson = self.lesson.clone();
                if self.whole {
                    if let Some(step) = crate::whole::retire(self, host, family, &lesson)
                        .map_err(AdvanceError::Retire)?
                    {
                        return Ok(step);
                    }
                }
                Ok(Step {
                    done: true,
                    ..Default::default()
                })
            }
            Phase::Edit => crate::whole::edit_once(self, t).map_err(AdvanceError::Host),
            Phase::Probe => crate::whole::probe_once(self, t).map_err(AdvanceError::Host),
            Phase::Pocket => crate::whole::pocket_once(self, t, host, family).map_err(AdvanceError::Values),
            Phase::Again => {
                self.phase = Phase::Idle;
                Ok(Step {
                    done: true,
                    report: Some(Report::Learned {
                        recalled: self.edited,
                        steps: 0,
                        loss: self.edits.last_loss,
                        candidate: false,
                    }),
                    ..Default::default()
                })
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
            && self.recalled(t, true).map_err(LessonError::Trainer)?;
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

/// Why building a routed block failed.
///
/// Upstream: `learner.zig`'s build error set.
#[derive(Debug)]
pub enum BuildError<E> {
    /// The router's refusal.
    Router(crate::router::RouterError),
    /// The choice's refusal.
    Subspace(crate::subspace::SubspaceError),
    /// The trainer's refusal.
    Trainer(E),
}

impl<E: fmt::Display> fmt::Display for BuildError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::Router(e) => write!(f, "{e}"),
            BuildError::Subspace(e) => write!(f, "{e}"),
            BuildError::Trainer(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for BuildError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BuildError::Router(e) => Some(e),
            BuildError::Subspace(e) => Some(e),
            BuildError::Trainer(e) => Some(e),
        }
    }
}

/// Why a lesson could not begin.
///
/// Upstream: `learner.zig:154  begin`'s error set.
#[derive(Debug)]
pub enum BeginError<E> {
    /// The pocket's heal.
    Heal(crate::whole::HealError<E>),
    /// A correction the host cannot place.
    CorrectionsUnsupported,
    /// A reroute with nothing open.
    NothingToRoute,
    /// More of a lesson with nothing open.
    NothingToContinue,
    /// The learned change is full.
    LearnedChangeFull,
    /// The lesson could not be read.
    Readable(crate::lesson_examples::Error),
    /// The whole lesson's start.
    Whole(crate::whole::WholeBeginError<E>),
    /// The trainer's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for BeginError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BeginError::Heal(e) => write!(f, "{e}"),
            BeginError::CorrectionsUnsupported => f.write_str("corrections unsupported"),
            BeginError::NothingToRoute => f.write_str("nothing to route"),
            BeginError::NothingToContinue => f.write_str("nothing to continue"),
            BeginError::LearnedChangeFull => f.write_str("learned change full"),
            BeginError::Readable(e) => write!(f, "{e}"),
            BeginError::Whole(e) => write!(f, "{e}"),
            BeginError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for BeginError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BeginError::Heal(e) => Some(e),
            BeginError::Readable(e) => Some(e),
            BeginError::Whole(e) => Some(e),
            BeginError::Host(e) => Some(e),
            _ => None,
        }
    }
}

/// Why a phase step failed.
///
/// Upstream: `learner.zig`'s error set over every phase.
#[derive(Debug)]
pub enum AdvanceError<E> {
    /// The checkpoint restore.
    Restore(crate::pocket_mark::RestoreError<E>),
    /// The routed build.
    Build(BuildError<E>),
    /// The planned steps.
    Lesson(LessonError<E>),
    /// A reroute.
    Reroute(crate::whole::RerouteError<E>),
    /// The save.
    Save(crate::whole::WholeSaveError<E>),
    /// Folding an edit open.
    Fold(crate::whole::FoldError<E>),
    /// A retire.
    Retire(crate::whole::RetireError<E>),
    /// The pocket lesson.
    Values(crate::pocket::StepError<E>),
    /// The host's refusal.
    Host(E),
}

impl<E: fmt::Display> fmt::Display for AdvanceError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdvanceError::Restore(e) => write!(f, "{e}"),
            AdvanceError::Build(e) => write!(f, "{e}"),
            AdvanceError::Lesson(e) => write!(f, "{e}"),
            AdvanceError::Reroute(e) => write!(f, "{e}"),
            AdvanceError::Save(e) => write!(f, "{e}"),
            AdvanceError::Fold(e) => write!(f, "{e}"),
            AdvanceError::Retire(e) => write!(f, "{e}"),
            AdvanceError::Values(e) => write!(f, "{e}"),
            AdvanceError::Host(e) => write!(f, "{e}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for AdvanceError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AdvanceError::Restore(e) => Some(e),
            AdvanceError::Build(e) => Some(e),
            AdvanceError::Lesson(e) => Some(e),
            AdvanceError::Reroute(e) => Some(e),
            AdvanceError::Save(e) => Some(e),
            AdvanceError::Fold(e) => Some(e),
            AdvanceError::Retire(e) => Some(e),
            AdvanceError::Values(e) => Some(e),
            AdvanceError::Host(e) => Some(e),
        }
    }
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
            fn normed(&mut self, _: usize, _: usize) -> &[u16] {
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
            fn residual(&mut self, _: usize, _: usize) -> &[u16] {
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

            fn set_site_need(&mut self, _block: usize, _value: f32) {}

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

        fn sites_frame(&mut self) {}

        fn sites_aim(&mut self, _layer: usize, _dir: &[f32], _weight: f32, _mean: f32) {}

        fn sites_clear(&mut self) {}

        fn set_sketched(&mut self, _rows: usize) {}
}
        let mut l: Learner<Never> = Learner::new();
        // the Never trainer is only a type witness
        let _ = Never {
            probe: crate::pocket_locate::Probe::default(),
        };
        assert_eq!(l.phase, Phase::Idle);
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
        fn normed(&mut self, _: usize, _: usize) -> &[u16] {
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
        fn residual(&mut self, _: usize, _: usize) -> &[u16] {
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

        fn set_site_need(&mut self, _block: usize, _value: f32) {}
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
    
        fn sites_frame(&mut self) {}

        fn sites_aim(&mut self, _layer: usize, _dir: &[f32], _weight: f32, _mean: f32) {}

        fn sites_clear(&mut self) {}

        fn set_sketched(&mut self, _rows: usize) {}
}

    /// The build script runs its phases and opens the block.
    #[test]
    fn the_block_is_built_and_routed() {
        let ids = [1u32, 2, 3, 4];
        let ex = crate::lesson_examples::Example {
            ids: &ids,
            start: 3,
            decide: 2,
            subject: 1,
            ..Default::default()
        };
        let mut l: Learner<Quiet> = Learner::new();
        l.choice = Some(crate::choice::Choice::new(1));
        l.asks = vec![vec![Vec::new(); 1]; 4];
        l.answers = vec![Owned::from(&ex)];
        l.lesson.train = vec![Owned::from(&ex)];
        l.lesson.steps = 1;
        l.whole = false;
        for kind in [Kind::Fact, Kind::Fact, Kind::Other, Kind::Other, Kind::Other] {
            l.routing.push(Asked {
                ex: Owned::from(&ex),
                kind,
                full: Some(Owned::from(&ex)),
            });
        }
        let mut t = Quiet {
            probe: crate::pocket_locate::Probe::default(),
            projected: vec![0.0; crate::learn_shape::CANDIDATES * 8],
        };
        for _ in 0..20 {
            l.build_once(&mut t).expect("a build step");
            if l.phase == Phase::Steps {
                break;
            }
        }
        assert!(l.opened);
        assert_eq!(l.phase, Phase::Steps);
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
