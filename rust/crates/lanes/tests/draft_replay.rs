//! Draft replay: a request replayed from a kept state taken mid-reply
//! re-accepts its drafts and always moves on.
//!
//! Port of `zig/src/core/lanes/draft_replay_test.zig` (264 lines; 2 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Shared`, `SharedBackend`, `Strict`,
//! `base`). Labelled adaptations: `Seen` keeps its hold position/rounds in an
//! `Rc<RefCell<SeenState>>` so the walk can take rounds while `Drafted` owns
//! the wrapper; the live target is an `Rc<RefCell<Fake>>` reached through
//! `SharedBackend` (upstream's raw `target.backend()` pointer) for cache/save;
//! the `Drafted` is behind `Rc<RefCell<Drafted<'static>>>` so the mid-reply
//! hand-back can call `adopt` between engine steps; `OneStreamOnly`,
//! `ReplayStalled`, `PositionStuck`, `NoHeldRound` map to
//! `Error::Backend(name)`; `save_for_test` returns the boxed `Vec<u32>` the
//! port's `drop_saved` frees.

mod harness;

use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::LazyLock;

use harness::{base, FakeDrafter, Shared, SharedBackend, Strict};
use tensorfold_lanes::backend::{Backend, FixedClock};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Reuse, Spec, Stream};
use tensorfold_lanes::Error;

static PROMPT: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const MAX_NEW: usize = 28;

static COSTS: LazyLock<Vec<Cost>> = LazyLock::new(|| {
    (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect()
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Mtp,
    Dflash2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    at: usize,
    gained: usize,
    drafted: u64,
    accepted: u64,
}

struct HeldRound {
    position: u64,
    drafts: Vec<u32>,
}

#[derive(Default)]
struct SeenState {
    position: u64,
    rounds: Vec<HeldRound>,
}

fn take_round(state: &Rc<RefCell<SeenState>>) -> Option<HeldRound> {
    let mut s = state.borrow_mut();
    if s.rounds.is_empty() {
        None
    } else {
        Some(s.rounds.remove(0))
    }
}

/// The drafter in front of the fake one, keeping each held round's position
/// and drafts until a step verifies them.
struct Seen {
    inner: Shared,
    state: Rc<RefCell<SeenState>>,
}

impl Drafter for Seen {
    fn taps(&self) -> &[u32] {
        self.inner.taps()
    }
    fn facts(&self) -> Facts<'_> {
        self.inner.facts()
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.open(s)
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.inner.absorb(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        if items.len() != 1 {
            return Err(Error::Backend("OneStreamOnly".into()));
        }
        self.state.borrow_mut().position = items[0].position;
        self.inner.hold_legacy(items)
    }
    fn held(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.inner.held(streams, out)?;
        let position = self.state.borrow().position;
        let drafts = out[0].to_vec();
        self.state.borrow_mut().rounds.push(HeldRound { position, drafts });
        Ok(())
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s);
    }
    fn has_chances(&self) -> bool {
        self.inner.has_chances()
    }
    fn chances(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        self.inner.chances(s, out)
    }
}

enum Under<'a> {
    Plain(SharedBackend<Fake>),
    Wrapped(SharedBackend<Drafted<'a>>),
}

impl Under<'_> {
    fn backend(&mut self) -> &mut dyn Backend {
        match self {
            Under::Plain(f) => f,
            Under::Wrapped(d) => d,
        }
    }
}

/// Exact verification: drafts are accepted while each equals the plain decode
/// at `position + j`, none after a miss.
fn leading(plain: &[u32], position: u64, drafts: &[u32]) -> u64 {
    for (j, d) in drafts.iter().enumerate() {
        let at = position + j as u64;
        if at >= plain.len() as u64 || plain[at as usize] != *d {
            return j as u64;
        }
    }
    drafts.len() as u64
}

/// A kept state between two steps: its first `at` rows of `context`, the
/// prompt and the reply so far.
struct Point {
    saved: *mut Vec<u32>,
    at: u32,
    context: Vec<u32>,
}

struct Run {
    tokens: Vec<u32>,
    steps: Vec<Step>,
    cached: u32,
}

fn model(path: Path) -> Model<'static> {
    match path {
        Path::Mtp => Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: COSTS.as_slice(),
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        Path::Dflash2 => base(),
    }
}

struct Opts<'a> {
    ask: &'a [u32],
    new: usize,
    saved: Option<*mut Vec<u32>>,
    at: u32,
    points: Option<&'a mut Vec<Point>>,
    plain: &'a [u32],
    handback: Option<usize>,
}

impl<'a> Opts<'a> {
    fn new(plain: &'a [u32]) -> Opts<'a> {
        Opts {
            ask: &PROMPT,
            new: MAX_NEW,
            saved: None,
            at: 0,
            points: None,
            plain,
            handback: None,
        }
    }
}

/// One run to its end: restored from `saved`, keeping the cache per step in
/// `points`, handed back after `handback`.
fn run(path: Path, o: Opts<'_>) -> Result<Run, Error> {
    let ask = o.ask;
    let new = o.new;
    let plain = o.plain;
    let fake_rc = Rc::new(RefCell::new(Fake::new()));
    let seen_state = Rc::new(RefCell::new(SeenState::default()));
    let mut wrapped_rc: Option<Rc<RefCell<Drafted<'static>>>> = None;
    let (cfg, mut under) = match path {
        Path::Mtp => {
            let cfg = Config::new(&model(path), 16, 15)?;
            (cfg, Under::Plain(SharedBackend(fake_rc.clone())))
        }
        Path::Dflash2 => {
            let head = Shared::new(FakeDrafter::default());
            let seen = Seen {
                inner: head,
                state: seen_state.clone(),
            };
            let strict = Strict::with_inner(Box::new(SharedBackend(fake_rc.clone())));
            let wrapped: Drafted<'static> = Drafted::init(Box::new(strict), Box::new(seen))?;
            let cfg = Config::new(&wrapped.facts(model(path)), 16, 15)?;
            let rc = Rc::new(RefCell::new(wrapped));
            wrapped_rc = Some(rc.clone());
            (cfg, Under::Wrapped(SharedBackend(rc)))
        }
    };
    let lookup = SuffixLookup::new(Params {
        min_match: 1000,
        ..Params::default()
    })?;
    let mut spec = Spec::new("r", ask, new as u32);
    spec.eos = &[];
    spec.drafts = true;
    spec.proposer = Some(Box::new(lookup));
    spec.reuse = Reuse {
        saved: o.saved.map_or(std::ptr::null_mut(), |p| p as *mut c_void),
        at: o.at,
        ..Reuse::default()
    };
    let mut clock = FixedClock::default();
    let mut s = Stream::init(spec);
    let mut steps: Vec<Step> = Vec::new();
    let mut points = o.points;
    {
        let mut engine = Engine::init(&cfg, under.backend(), &mut clock);
        let ptr = &mut s as *mut Stream<'_>;
        // SAFETY: local live stream, never moved.
        unsafe { engine.add_stream(ptr) }?;
        while engine.active_count() > 0 {
            if steps.len() > new + 2 {
                return Err(Error::Backend("ReplayStalled".into()));
            }
            let before = s.emitted().len();
            let drafted = s.drafted;
            let accepted = s.accepted;
            engine.step()?;
            let gained = s.emitted().len() - before;
            if before > 0 && gained == 0 && engine.active_count() > 0 {
                return Err(Error::Backend("PositionStuck".into()));
            }
            steps.push(Step {
                at: ask.len() + before,
                gained,
                drafted: s.drafted - drafted,
                accepted: s.accepted - accepted,
            });
            if path == Path::Dflash2 && s.drafted > drafted {
                let round = take_round(&seen_state)
                    .ok_or(Error::Backend("NoHeldRound".into()))?;
                assert_eq!(s.drafted - drafted, round.drafts.len() as u64);
                assert_eq!(
                    leading(plain, round.position, &round.drafts),
                    s.accepted - accepted
                );
            }
            if o.handback == Some(steps.len() - 1) && engine.active_count() > 0 {
                // SAFETY: live stream.
                assert!(unsafe { engine.detach(ptr) });
                seen_state.borrow_mut().rounds.clear();
                if path == Path::Dflash2 {
                    if let Some(w) = &wrapped_rc {
                        w.borrow_mut().adopt(ptr)?;
                    }
                }
                // SAFETY: detached stream.
                unsafe { engine.adopt(ptr)? };
            }
            if let Some(list) = points.as_mut() {
                let rows: Vec<u32> = {
                    let fake = fake_rc.borrow();
                    let lane = fake.lane_for_test(&s);
                    match lane {
                        Some(v) => v.history.to_vec(),
                        None => continue,
                    }
                };
                if s.emitted().len() >= new {
                    continue;
                }
                assert_eq!(&s.context[..rows.len()], rows.as_slice());
                // SAFETY: live stream; the saved copy is freed by free_points.
                let saved =
                    unsafe { fake_rc.borrow_mut().save_for_test(ptr, rows.len() as u32) }?;
                list.push(Point {
                    saved,
                    at: rows.len() as u32,
                    context: s.context.clone(),
                });
            }
        }
    }
    Ok(Run {
        tokens: s.emitted().to_vec(),
        steps,
        cached: s.cached,
    })
}

/// fake.next's one-token decode after the prompt: the reference every replay
/// must equal.
fn decode() -> Vec<u32> {
    let mut h = PROMPT.to_vec();
    while h.len() - PROMPT.len() < MAX_NEW {
        let next = fake::next(&h, None, h.len() as u64);
        h.push(next);
    }
    h[PROMPT.len()..].to_vec()
}

fn free_points(points: &[Point]) {
    let mut any = Fake::new();
    for p in points {
        // SAFETY: each saved pointer came from save_for_test and is freed once.
        unsafe { any.drop_saved(p.saved) };
    }
}

fn expect_same_rounds(want: &[Step], got: &[Step]) {
    assert_eq!(want.len(), got.len());
    for (w, g) in want.iter().zip(got) {
        assert_eq!(w, g);
    }
}

fn replay_all(path: Path) -> Result<(), Error> {
    let want = decode();
    let mut plain = PROMPT.to_vec();
    plain.extend_from_slice(&want); // the context every run must build
    let mut points: Vec<Point> = Vec::new();
    let whole = {
        let mut o = Opts::new(&plain);
        o.points = Some(&mut points);
        run(path, o)?
    };
    assert_eq!(want, whole.tokens);
    let mut after_accepts = 0usize;
    let mut reaccepted = 0u64;
    for p in &points {
        let done = p.context.len() - PROMPT.len();
        // the uninterrupted run had accepted drafts before this kept state:
        // the replay the fault forces from it
        let accepted_before: u64 = whole
            .steps
            .iter()
            .filter(|st| st.at < p.at as usize)
            .map(|st| st.accepted)
            .sum();
        if accepted_before > 0 {
            after_accepts += 1;
        }
        let replay = run(
            path,
            Opts {
                ask: &p.context,
                new: MAX_NEW - done,
                saved: Some(p.saved),
                at: p.at,
                ..Opts::new(&plain)
            },
        )?;
        let fresh = run(
            path,
            Opts {
                ask: &p.context,
                new: MAX_NEW - done,
                ..Opts::new(&plain)
            },
        )?;
        // every kept row stands, none verified again; the reply is the plain
        // decode's from there on
        assert_eq!(p.at, replay.cached);
        assert_eq!(&want[done..], replay.tokens.as_slice());
        assert_eq!(&want[done..], fresh.tokens.as_slice());
        for st in &replay.steps {
            reaccepted += st.accepted;
        }
        // MTP drafts from restored rows, so its rounds equal a fresh run's;
        // `run` checks the drafter's rounds itself
        if path == Path::Mtp {
            expect_same_rounds(&fresh.steps, &replay.steps);
        }
    }
    assert!(after_accepts >= 3); // replays from kept states taken after drafts were accepted
    // MTP drafts again from restored rows; the fake drafter cannot (no state
    // for them), so its re-accepts come below
    if path == Path::Mtp {
        assert!(reaccepted > 0);
    }
    // a hand-back after every step that follows an accepted draft: the held
    // drafts dropped, the drafter absorbs again
    let mut accepted = 0u64;
    let mut handbacks = 0usize;
    for (i, st) in whole.steps.iter().enumerate() {
        accepted += st.accepted;
        if accepted == 0 || i + 1 >= whole.steps.len() {
            continue;
        }
        let back = run(
            path,
            Opts {
                handback: Some(i),
                ..Opts::new(&plain)
            },
        )?;
        assert_eq!(want, back.tokens);
        let again: u64 = back.steps[i + 1..].iter().map(|later| later.accepted).sum();
        assert!(again > 0); // drafts after the hand-back are accepted again
        handbacks += 1;
    }
    assert!(handbacks >= 3);
    free_points(&points);
    Ok(())
}

/// Upstream: `draft_replay_test.zig:258  test "draft replay: MTP replayed from
/// any kept state re-accepts the same drafts, equals the plain decode, never
/// stalls"`.
#[test]
fn draft_replay_mtp_replayed_from_any_kept_state_re_accepts_the_same_drafts_equals_the_plain_decode_never_stalls() {
    replay_all(Path::Mtp).unwrap();
}

/// Upstream: `draft_replay_test.zig:262  test "draft replay: a DFlash2-style
/// drafter replayed from any kept state re-accepts drafts and never stalls"`.
#[test]
fn draft_replay_a_dflash2_style_drafter_replayed_from_any_kept_state_re_accepts_drafts_and_never_stalls() {
    replay_all(Path::Dflash2).unwrap();
}
