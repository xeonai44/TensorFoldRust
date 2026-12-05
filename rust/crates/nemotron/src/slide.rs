//! Nemotron's Sliding Weights learner: each lesson a new block of the
//! low-rank change at every layer, learned live.
//!
//! Port of `zig/src/families/nemotron/slide.zig` (403 lines), over the
//! trainer, the sites, the choice and the learned writes. macOS-gated.

#![cfg(target_os = "macos")]

use crate::adapters;
use crate::backend::Metal;
use crate::choice::Choice;
use crate::error::Error;
use crate::learned;
use crate::train::{self, Mode, StepResult, Trainer};

/// Token ids whose answer starts at `start`: the rows from start - 1 on
/// predict it (upstream slide.zig:11 Example — the port owns the ids
/// through a Vec).
#[derive(Clone, Debug)]
pub struct Example {
    pub ids: Vec<u32>,
    pub start: u32,
}

/// One fact's examples; `more` another round, `undo` one back, `commit`
/// a weight change, `save` it into the shards (upstream slide.zig:15
/// Lesson — the port owns the examples through Vecs).
#[derive(Clone, Default)]
pub struct Lesson {
    pub train: Vec<Example>,
    pub held: Vec<Example>,
    pub near: Vec<Example>,
    pub keep: Vec<Example>,
    pub undo: bool,
    pub steps: u32,
    pub more: bool,
    pub commit: bool,
    pub save: bool,
}

/// The round's outcome (upstream slide.zig:26 Report).
#[derive(Clone, Debug)]
pub enum Report {
    Learned { recalled: bool, steps: u32, loss: f32 },
    Failed(String),
}

/// One bounded unit's outcome (upstream slide.zig:32 Step).
#[derive(Clone, Debug)]
pub struct Step {
    pub done: bool,
    pub changed: bool,
    pub report: Option<Report>,
}

impl Step {
    fn done() -> Step {
        Step {
            done: true,
            changed: false,
            report: None,
        }
    }

    fn more(changed: bool) -> Step {
        Step {
            done: false,
            changed,
            report: None,
        }
    }

    fn changed() -> Step {
        Step {
            done: true,
            changed: true,
            report: None,
        }
    }

    fn learned(recalled: bool, steps: u32, loss: f32) -> Step {
        Step {
            done: true,
            changed: true,
            report: Some(Report::Learned {
                recalled,
                steps,
                loss,
            }),
        }
    }

    fn failed(e: &Error) -> Step {
        Step {
            done: true,
            changed: true,
            report: Some(Report::Failed(e.to_string())),
        }
    }
}

const MAX_STEPS: u32 = 400;
const CHECK_EVERY: u32 = 20;
/// steps a lesson takes once it is a plain weight change, before its
/// near misses are mined (upstream slide.zig:38 plain_steps)
const PLAIN_STEPS: u32 = 60;
/// earlier lessons' answers kept steady at most, the oldest giving way
/// (upstream slide.zig:39 replay_cap)
const REPLAY_CAP: usize = 64;

/// How far above every steady row's cosine with the gate's direction a
/// row's must be for the block to act on it (upstream slide.zig:42
/// gate_margin).
const GATE_MARGIN: f32 = 0.02;

/// How much each steady row weighs against the fact's rows when a
/// lesson becomes a plain weight change (upstream slide.zig:45 hold).
const HOLD: f64 = 1.0;

/// A new lesson first sketches and measures what its block must avoid
/// and read (build), then learns (steps) (upstream slide.zig:48 Phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Build,
    Steps,
    Undo,
    Commit,
    Save,
}

/// The Sliding Weights learner (upstream slide.zig:55 Learner — the
/// port owns the examples' ids and holds the backend through the
/// caller's borrow).
pub struct Learner<'m> {
    b: *mut Metal<'m>,
    trainer: Option<Trainer<'m>>,
    lesson: Lesson,
    phase: Phase,
    /// this round's examples in order
    plan: Vec<TurnEntry>,
    /// the plan's next example
    at: usize,
    /// Adam steps this round
    taken: u32,
    /// the round's fact answers' summed loss
    loss: f32,
    /// earlier lessons' answers, owned
    replay: Vec<Example>,
    /// the last lesson's answers, owned, joining replay when the next
    /// lesson begins
    last: Vec<Example>,
    /// the last lesson's rounds still in the weights
    kept_rounds: u32,
    /// the last lesson opened the block now last in the change
    opened: bool,
    /// examples a new lesson has sketched or projected so far
    built: usize,
    /// the new block's directions and gates, as its examples are projected
    choice: Option<Choice>,
    /// fact answer rows projected
    answers: u32,
    can_undo: bool,
    /// the last lesson is a plain weight change, which an undo takes out whole
    plain: bool,
    /// rounds begun, which seeds each round's order
    rounds: u64,
}

/// The plan's entry (the port owns the ids the turns borrow).
struct TurnEntry {
    ids: Vec<u32>,
    start: u32,
    fact: bool,
    last: bool,
}

impl<'m> Learner<'m> {
    /// (upstream slide.zig:81 init)
    pub fn new(b: *mut Metal<'m>) -> Learner<'m> {
        Learner {
            b,
            trainer: None,
            lesson: Lesson {
                steps: MAX_STEPS,
                ..Lesson::default()
            },
            phase: Phase::Idle,
            plan: Vec::new(),
            at: 0,
            taken: 0,
            loss: 0.0,
            replay: Vec::new(),
            last: Vec::new(),
            kept_rounds: 0,
            opened: false,
            built: 0,
            choice: None,
            answers: 0,
            can_undo: false,
            plain: false,
            rounds: 0,
        }
    }

    /// Start a lesson's round; its examples must stay valid until its
    /// last step (upstream slide.zig:93 begin).
    pub fn begin(&mut self, lesson: Lesson) -> Result<(), Error> {
        assert!(self.phase == Phase::Idle);
        self.lesson = lesson;
        let (train_n, undo, commit, save, more) = (
            !self.lesson.train.is_empty(),
            self.lesson.undo,
            self.lesson.commit,
            self.lesson.save,
            self.lesson.more,
        );
        let lengths_ok = {
            let l = &self.lesson;
            [&l.train, &l.held, &l.near, &l.keep]
                .iter()
                .all(|xs| xs.iter().all(|ex| {
                    ex.start >= 1
                        && (ex.start as usize) < ex.ids.len()
                        && ex.ids.len() - 1 <= train::MAX_ROWS
                }))
        };
        if undo {
            self.phase = Phase::Undo;
            return Ok(());
        }
        if commit || save {
            self.phase = if save {
                Phase::Save
            } else {
                Phase::Commit
            };
            return Ok(());
        }
        if !train_n {
            return Ok(());
        }
        if !lengths_ok {
            return Err(Error::ExampleTooLong);
        }
        // Safety: the trainer holds the backend; the weights outlive it.
        let weights: *mut crate::weights::Weights =
            unsafe { &mut (*self.b).model_mut().weights } as *mut _;
        if self.trainer.is_none() {
            // Safety: the model the owner holds.
            let device = unsafe { &*self.b }.model().gpu.device();
            let config = unsafe { &*self.b }.model().config.clone();
            self.choice = Some(Choice::new(config.layers));
            self.trainer = Some(Trainer::init(unsafe { &mut *self.b })?);
            let _ = device;
        }
        if more {
            if !self.opened {
                return Err(Error::NothingToContinue);
            }
            return self.start_round();
        }
        let train_copy = self.lesson.train.clone();
        self.settle_last(&train_copy)?;
        let rank = self.trainer.as_ref().unwrap().sites.rank;
        if rank + adapters::BLOCK > adapters::MAX_RANK {
            return Err(Error::LearnedChangeFull);
        }
        let t = self.trainer.as_mut().unwrap();
        t.sites.clear();
        t.clear_sketched();
        self.built = 0;
        self.phase = Phase::Build;
        let _ = weights;
        Ok(())
    }

    /// A round's steps from the open block as it is now, which an undo
    /// comes back to (upstream slide.zig:119 start).
    fn start_round(&mut self) -> Result<(), Error> {
        let steps = self.lesson.steps.clamp(1, MAX_STEPS);
        if self.plain {
            self.schedule_plain(steps)?;
        } else {
            self.schedule(steps)?;
        }
        // Safety: the trainer holds the backend.
        let t = self.trainer.as_mut().unwrap();
        let _ = unsafe { &mut *self.b };
        t.sites.keep();
        self.can_undo = true;
        self.at = 0;
        self.taken = 0;
        self.loss = 0.0;
        self.phase = Phase::Steps;
        Ok(())
    }

    /// (upstream slide.zig:133 abort)
    pub fn abort(&mut self) {
        self.phase = Phase::Idle;
    }

    /// One bounded unit: one example sketched, one step of learning
    /// (with the held-out check every few), or the undo (upstream
    /// slide.zig:136 step).
    pub fn step(&mut self) -> Step {
        match self.advance() {
            Ok(s) => s,
            Err(e) => {
                if self.phase == Phase::Steps {
                    self.trainer.as_mut().unwrap().sites.restore();
                }
                self.phase = Phase::Idle;
                Step::failed(&e)
            }
        }
    }

    fn advance(&mut self) -> Result<Step, Error> {
        match self.phase {
            Phase::Idle => Ok(Step::done()),
            Phase::Undo => {
                self.phase = Phase::Idle;
                if self.plain {
                    // Safety: the weights outlive the trainer.
                    let weights: &mut crate::weights::Weights = unsafe {
                        &mut (*(&mut *self.b).m).weights
                    };
                    let t = self.trainer.as_mut().unwrap();
                    t.sites.close();
                    t.sites.attach(weights, true);
                    self.plain = false;
                    self.opened = false;
                    self.kept_rounds = 0;
                    return Ok(Step::changed());
                }
                if !self.can_undo {
                    return Ok(Step::done());
                }
                self.trainer.as_mut().unwrap().sites.restore();
                self.can_undo = false;
                self.kept_rounds = self.kept_rounds.saturating_sub(1);
                Ok(Step::changed())
            }
            Phase::Build => self.build_once(),
            Phase::Steps => self.step_once(),
            Phase::Commit => self.commit_once(),
            Phase::Save => self.save_once(),
        }
    }

    /// Every lesson made a weight change, folded into its layers'
    /// output projections and written into the shards (upstream
    /// slide.zig:163 saveOnce).
    fn save_once(&mut self) -> Result<Step, Error> {
        self.phase = Phase::Idle;
        let Some(t) = &mut self.trainer else {
            return Ok(Step::done());
        };
        let ranks =
            t.sites.rank - usize::from(self.opened && !self.plain) * adapters::BLOCK;
        if ranks == 0 {
            return Ok(Step::done());
        }
        // Safety: the model the owner holds; the write's reads and the
        // shard edits ride it.
        let b = unsafe { &mut *self.b };
        let m = b.model();
        let t0 = std::time::Instant::now();
        let bytes = learned::write(
            &m.dir,
            &m.checkpoint,
            &m.weights,
            &m.config,
            &t.sites,
            ranks,
        )?;
        eprintln!(
            "slide: {} lessons written into the model's weights: {} MB of output projections into its shards in {:.1} s",
            ranks / adapters::BLOCK,
            bytes >> 20,
            t0.elapsed().as_secs_f64()
        );
        Ok(Step::done())
    }

    /// The kept lesson made a plain change of the weights: each layer's
    /// directions refit to hold steady rows still (upstream slide.zig
    /// :179 commitOnce).
    fn commit_once(&mut self) -> Result<Step, Error> {
        self.phase = Phase::Idle;
        if !self.opened || self.kept_rounds == 0 {
            return Ok(Step::done());
        }
        // Safety: the weights outlive the trainer.
        let weights: &mut crate::weights::Weights =
            unsafe { &mut (*(&mut *self.b).m).weights };
        let t = self.trainer.as_mut().unwrap();
        let c = self.choice.as_mut().unwrap();
        for k in 0..t.sites.list.len() {
            c.refit(k, HOLD)?;
        }
        t.sites.plain(&c.coef);
        t.sites.attach(weights, true);
        let _ = t;
        self.plain = true;
        eprintln!(
            "slide: lesson {} is now a plain weight change; it learns on beside the answers it must keep",
            t.sites.first() / adapters::BLOCK + 1
        );
        self.schedule_plain(PLAIN_STEPS)?;
        self.trainer.as_mut().unwrap().sites.keep();
        self.can_undo = false;
        self.at = 0;
        self.taken = 0;
        self.loss = 0.0;
        self.phase = Phase::Steps;
        Ok(Step::more(true))
    }

    /// One example at a time: what must stay and the fact sketched,
    /// then projected; then the block chosen and opened (upstream
    /// slide.zig:204 buildOnce).
    fn build_once(&mut self) -> Result<Step, Error> {
        // the lists' picks, cloned through the shared reads first
        let (facts, keep, near, replay) = (
            self.lesson.train.clone(),
            self.lesson.keep.clone(),
            self.lesson.near.clone(),
            self.replay.clone(),
        );
        let facts_len = facts.len();
        let steady = keep.len() + near.len() + replay.len();
        let i = self.built;
        self.built += 1;
        if i < steady {
            let ex = pick(&[&keep, &near, &replay], i).clone();
            return self.sketch(&ex, Mode::Avoid);
        }
        let i = i - steady;
        if i < facts_len {
            let ex = facts[i].clone();
            return self.sketch(&ex, Mode::Seek);
        }
        let i = i - facts_len;
        if i == 0 {
            let t = self.trainer.as_mut().unwrap();
            t.sites.frame();
            let c = self.choice.as_mut().unwrap();
            c.reset();
            self.answers = 0;
        }
        if i < steady {
            let ex = pick(&[&keep, &near, &replay], i).clone();
            let t = self.trainer.as_mut().unwrap();
            let _ = t.step(&ex.ids, ex.start as usize, Mode::Project)?;
            // Safety: the weights outlive the trainer.
            let weights: &mut crate::weights::Weights =
                unsafe { &mut (*(&mut *self.b).m).weights };
            let c = self.choice.as_mut().unwrap();
            for k in 0..t.sites.list.len() {
                let projected = t.projected(k, ex.ids.len() - 1).to_vec();
                c.add(k, &projected, false, ex.start as usize - 1, true);
            }
            let _ = weights;
            return Ok(Step::more(false));
        }
        let i = i - steady;
        if i < facts_len {
            let ex = facts[i].clone();
            let t = self.trainer.as_mut().unwrap();
            let _ = t.step(&ex.ids, ex.start as usize, Mode::Project)?;
            self.answers += (ex.ids.len() - ex.start as usize) as u32;
            t.sites_head();
            let c = self.choice.as_mut().unwrap();
            for k in 0..t.sites.list.len() {
                let projected =
                    t.projected(k, ex.ids.len() - 1)[(ex.start as usize - 1) * adapters::CANDIDATES..]
                        .to_vec();
                c.add(k, &projected, true, 0, false);
            }
            return Ok(Step::more(false));
        }
        {
            let c = self.choice.as_mut().unwrap();
            c.choose(GATE_MARGIN)?;
        }
        let coef = self.choice.as_ref().unwrap().coef.clone();
        let t = self.trainer.as_mut().unwrap();
        t.sites.open(&coef)?;
        // Safety: the weights outlive the trainer.
        let weights: &mut crate::weights::Weights =
            unsafe { &mut (*(&mut *self.b).m).weights };
        t.sites.attach(weights, true);
        self.opened = true;
        self.gate();
        self.start_round()?;
        Ok(Step::more(false))
    }

    fn sketch(&mut self, ex: &Example, mode: Mode) -> Result<Step, Error> {
        let t = self.trainer.as_mut().unwrap();
        let _ = t.step(&ex.ids, ex.start as usize, mode)?;
        Ok(Step::more(false))
    }

    /// The new block's gate at each layer: above every steady row's
    /// share there, shut where no fact row clears it (upstream slide.zig
    /// :247 gate).
    fn gate(&mut self) {
        let t = self.trainer.as_mut().unwrap();
        let c = self.choice.as_ref().unwrap();
        let k = t.sites.first() / adapters::BLOCK;
        let mut open = 0usize;
        let mut reach = 0u64;
        let mut firsts = 0u64;
        let tau = c.tau.clone();
        let hits = c.hits.clone();
        let opens = c.opens.clone();
        for (site, (tau, (hits, opens))) in t
            .sites
            .list
            .iter()
            .zip(tau.iter().zip(hits.iter().zip(opens.iter())))
        {
            unsafe {
                *site.gate(k) = *tau;
            }
            open += usize::from(*hits > 0);
            reach += *hits as u64;
            firsts += *opens as u64;
        }
        let mean = 100.0 * reach as f64 / ((open * self.answers as usize).max(1)) as f64;
        let first = firsts as f64 / c.heads.len().max(1) as f64;
        eprintln!(
            "slide: block {} acts at {} of {} layers, on {:.0}% of the fact's answer rows there; first rows at {:.1}",
            k + 1,
            open,
            t.sites.list.len(),
            mean,
            first
        );
    }

    /// One example's gradients, Adam after each fact answer and its
    /// twin; every few steps the held-out answers are read (upstream
    /// slide.zig:264 stepOnce).
    fn step_once(&mut self) -> Result<Step, Error> {
        let (ids, start, fact, last) = {
            let turn = &self.plan[self.at];
            (turn.ids.clone(), turn.start, turn.fact, turn.last)
        };
        let got: StepResult = {
            let t = self.trainer.as_mut().unwrap();
            t.step(&ids, start as usize, if last { Mode::Learn } else { Mode::Grad })?
        };
        if !got.loss.is_finite() {
            return Err(Error::NonfiniteStep);
        }
        self.at += 1;
        if fact {
            self.loss += got.loss;
        }
        if !last {
            return Ok(Step::more(false));
        }
        self.taken += 1;
        let end = self.at == self.plan.len();
        if self.plain && !end {
            return Ok(Step::more(true));
        }
        let back = (self.taken % CHECK_EVERY == 0 || end) && self.recalled()?;
        if !back && !end {
            return Ok(Step::more(true));
        }
        self.phase = Phase::Idle;
        self.kept_rounds += 1;
        let loss = self.loss / self.taken as f32;
        Ok(Step::learned(back, self.taken, loss))
    }

    /// Whether every held-out answer comes back token for token (each
    /// its row's likeliest) (upstream slide.zig:284 recalled).
    fn recalled(&mut self) -> Result<bool, Error> {
        if self.lesson.held.is_empty() {
            return Ok(false);
        }
        for ex in &self.lesson.held {
            let t = self.trainer.as_mut().unwrap();
            if !t.step(&ex.ids, ex.start as usize, Mode::Loss)?.recalled {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The last lesson's answers into replay if a round of it stayed
    /// (else its block out); this lesson's are last (upstream slide.zig
    /// :290 settleLast).
    fn settle_last(&mut self, answers: &[Example]) -> Result<(), Error> {
        let now = answers.to_vec();
        if self.opened && self.kept_rounds == 0 {
            // Safety: the weights outlive the trainer.
            let weights: &mut crate::weights::Weights =
                unsafe { &mut (*(&mut *self.b).m).weights };
            let t = self.trainer.as_mut().unwrap();
            t.sites.close();
            t.sites.attach(weights, true);
        }
        self.opened = false;
        self.plain = false;
        if self.kept_rounds > 0 {
            for ex in &self.last {
                if self.replay.len() == REPLAY_CAP {
                    self.replay.remove(0);
                }
                self.replay.push(ex.clone());
            }
        }
        self.last = now;
        self.kept_rounds = 0;
        Ok(())
    }

    /// A plain change's steps: a fact answer, then two steady ones as
    /// they were (twins twice as often), Adam after (upstream slide.zig
    /// :307 schedulePlain).
    fn schedule_plain(&mut self, steps: u32) -> Result<(), Error> {
        self.rounds += 1;
        let mut deck = DeckState {
            facts: Deck::new(&[&self.lesson.train]),
            steady: Deck::new(&[
                &self.lesson.keep,
                &self.lesson.near,
                &self.lesson.near,
                &self.replay,
            ]),
        };
        self.plan.clear();
        for _ in 0..steps {
            let alone = deck.steady.cards.is_empty();
            let (f, steady_pair) = deck.draw(alone, self.rounds);
            self.plan.push(TurnEntry {
                ids: f.ids.clone(),
                start: f.start,
                fact: true,
                last: alone,
            });
            if let Some((s0, s1)) = steady_pair {
                self.plan.push(TurnEntry {
                    ids: s0.ids.clone(),
                    start: s0.start,
                    fact: false,
                    last: false,
                });
                self.plan.push(TurnEntry {
                    ids: s1.ids.clone(),
                    start: s1.start,
                    fact: false,
                    last: true,
                });
            }
        }
        Ok(())
    }

    /// The round's steps: the fact's answers in fresh orders (upstream
    /// slide.zig:323 schedule).
    fn schedule(&mut self, steps: u32) -> Result<(), Error> {
        self.rounds += 1;
        let mut deck = DeckState {
            facts: Deck::new(&[&self.lesson.train]),
            steady: Deck::new(&[]),
        };
        self.plan.clear();
        for _ in 0..steps {
            let f = deck.draw_fact(self.rounds);
            self.plan.push(TurnEntry {
                ids: f.ids.clone(),
                start: f.start,
                fact: true,
                last: true,
            });
        }
        Ok(())
    }
}

/// The decks the schedules draw from (upstream slide.zig:332 Deck — the
/// port holds the two in one state, the shuffle seeded by the round).
struct DeckState<'a> {
    facts: Deck<'a>,
    steady: Deck<'a>,
}

impl DeckState<'_> {
    fn draw_fact(&mut self, round: u64) -> &Example {
        self.facts.draw(round)
    }

    /// A fact answer, then two steady ones (the pair only when the
    /// steady deck has cards — upstream's `if (!alone)`).
    fn draw(&mut self, alone: bool, round: u64) -> (&Example, Option<(&Example, &Example)>) {
        let f = self.facts.draw(round);
        if alone {
            return (f, None);
        }
        let s0 = self.steady.draw(round);
        let s1 = self.steady.draw(round);
        (f, Some((s0, s1)))
    }
}

/// Example i of the lists in turn (upstream slide.zig:340 pick).
fn pick<'a>(lists: &[&'a [Example]], i: usize) -> &'a Example {
    let mut at = i;
    for xs in lists {
        if at < xs.len() {
            return &xs[at];
        }
        at -= xs.len();
    }
    unreachable!("the built count stays within the lists")
}

/// Examples dealt in shuffled passes: every one once before any comes
/// again (upstream slide.zig:351 Deck).
struct Deck<'a> {
    cards: Vec<&'a Example>,
    next: usize,
}

impl<'a> Deck<'a> {
    fn new(parts: &[&'a [Example]]) -> Deck<'a> {
        let mut cards = Vec::new();
        for p in parts {
            cards.extend(p.iter());
        }
        Deck {
            next: cards.len(),
            cards,
        }
    }

    /// (upstream slide.zig:365 draw — a shuffled pass, then in order)
    fn draw(&mut self, round: u64) -> &'a Example {
        if self.next == self.cards.len() {
            shuffle(&mut self.cards, round);
            self.next = 0;
        }
        self.next += 1;
        self.cards[self.next - 1]
    }
}

/// The pass's shuffle (upstream's DefaultPrng shuffle — the port's
/// deterministic fill, the exact stream not a fixture).
fn shuffle(cards: &mut [&Example], round: u64) {
    // a linear-congruential pass, seeded by the round
    let mut state = round | 1;
    for i in (1..cards.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = (state >> 33) as usize % (i + 1);
        cards.swap(i, j);
    }
}
