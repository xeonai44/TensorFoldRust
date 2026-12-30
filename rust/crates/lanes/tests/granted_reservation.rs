//! Shared head reservations under granted depths: bounds, zero rows, hold
//! prices, probes and the proposer's one ask.
//!
//! Port of `zig/src/core/lanes/granted_reservation_test.zig` (346 lines; 9
//! walks at `:83`, `:95`, `:114`, `:139`, `:151`, `:164`, `:174`, `:198`,
//! `:343`). All 9 walks are mirrored.
//!
//! Labelled adaptations: `Config`, `Fake` and `FixedClock` are leaked to
//! `'static` in `Setup` because Rust's `Engine` borrows them while the test
//! also reaches the rules and plans (upstream keeps them as struct fields and
//! takes pointers); `e.arena.reset` is not public and no `shared_drafts`
//! temporary reaches the arena, so it is omitted; `@memset(rule.rates(..))`
//! seeds the stream's public `depth` state after `rates` builds it (the same
//! adaptation as `tests/shared_head_cost_check.rs`); upstream's pointer
//! proposer and `Scripted` drafter become `Proposer`/`Drafter` impls sharing
//! `Rc<Cell>`/`Rc<RefCell<_>>` state; the `FakeDrafter` lane history and held
//! count are read through test-only accessors added to `tests/harness`.

mod harness;
mod pricing_support;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use harness::{FakeDrafter, Strict};
use tensorfold_lanes::Error;
use tensorfold_lanes::Sampling;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::hold_price::HoldCost;
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};

const PROMPT: [u32; 3] = [1, 2, 3];
const CODE: [u32; 4] = [11, 12, 13, 14];

#[derive(Clone, Copy)]
struct Options {
    batch_rows: u32,
    plain_guard: bool,
    hold_ms: Option<f64>,
    legacy: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            batch_rows: 32,
            plain_guard: false,
            hold_ms: None,
            legacy: false,
        }
    }
}

/// A shared round's head streams with chosen last grants and cached chances;
/// a row costs 9 + width ms, overhead 8 ms.
struct Setup {
    cfg: &'static Config,
    e: Engine<'static>,
    streams: Vec<Box<Stream<'static>>>,
    plans: Vec<Plan<'static>>,
    heads: [usize; 3],
    out: [i64; 3],
    n: usize,
}

impl Setup {
    /// Upstream: `granted_reservation_test.zig:26  fn init`.
    fn init(o: Options, n: usize) -> Setup {
        let costs: Vec<Cost> = (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 9.0 + f64::from(w),
            })
            .collect();
        let mut holds: [HoldCost; 1] = [HoldCost {
            streams: 2,
            depth: 1,
            ms: 0.0,
        }];
        let mut m = Model {
            exact_width: 16,
            drafts: 7,
            mtp: true,
            speculate: true,
            speculate_early: false,
            allocate_shared_drafts: true,
            window_costs: &costs,
            hidden_rows: true,
            batch_rows: o.batch_rows,
            max_streams: 4,
            plain_guard: o.plain_guard,
            draft_streams: true,
            ..Model::default()
        };
        if o.legacy {
            m.limit_shared_drafts = true;
            m.mtp_step_ms = 0.5;
        } else {
            m.draft_probabilities = true;
            m.granted_depth = true;
        }
        if let Some(ms) = o.hold_ms {
            holds[0] = HoldCost {
                streams: 2,
                depth: 1,
                ms,
            };
            m.hold_costs = &holds;
        }
        let mut cfg = Config::new(&m, 16, 15).unwrap();
        cfg.timed = false;
        cfg.k.grant_slack = 1;
        cfg.k.short_slack = 0;
        cfg.k.draft_slack = 2;
        let cfg: &'static Config = Box::leak(Box::new(cfg));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let mut e = Engine::init(cfg, target, clock);
        e.alone = false;
        let mut streams: Vec<Box<Stream<'static>>> = (0..n)
            .map(|_| {
                Box::new(Stream::init(Spec {
                    id: "reserve",
                    prompt: &PROMPT,
                    ..Spec::new("reserve", &PROMPT, 128)
                }))
            })
            .collect();
        let plans: Vec<Plan<'static>> = streams
            .iter_mut()
            .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 0, Kind::None))
            .collect();
        Setup {
            cfg,
            e,
            streams,
            plans,
            heads: [0, 1, 2],
            out: [0; 3],
            n,
        }
    }

    /// Stream `i`'s last verified grant, whether it left held drafts
    /// unverified, and the drafts it expected to keep.
    fn history(&mut self, i: usize, granted: Option<u32>, short: bool, gain: Option<f64>) {
        self.streams[i].granted = granted;
        self.streams[i].grant_short = short;
        self.streams[i].grant_gain = gain;
    }

    /// The chances the stream's last full head round priced, `head` then
    /// `tail` for every depth past it.
    fn chain(&mut self, i: usize, head: &[f64], tail: f64) {
        let c = &mut self.streams[i].draft_chances;
        c.extend_from_slice(head);
        while c.len() < self.cfg.most_drafts as usize {
            c.push(tail);
        }
    }

    fn budgets(&mut self) -> Vec<i64> {
        shared_drafts::budgets(
            &mut self.e,
            &self.plans[..self.n],
            &self.heads[..self.n],
            &mut self.out[..self.n],
        )
        .unwrap();
        self.out[..self.n].to_vec()
    }
}

/// Upstream: `granted_reservation_test.zig:83  test "a reservation stays
/// within the stream's last grant plus its slack, the deepest chain only
/// before any grant"`.
#[test]
fn a_reservation_stays_within_the_streams_last_grant_plus_its_slack() {
    let mut s = Setup::init(Options::default(), 3);
    s.history(0, Some(2), false, None); // every held draft was verified: one more
    s.chain(0, &[], 0.9);
    s.history(1, Some(2), true, None); // drafts were left unverified: the grant
    s.chain(1, &[], 0.8);
    s.chain(2, &[], 0.7); // never granted
    assert_eq!(s.budgets(), [3, 2, 7]);
}

/// Upstream: `granted_reservation_test.zig:95  test "a fresh reservation of
/// none stays none: no slack, probe or hold price brings the hold back"`.
#[test]
fn a_fresh_reservation_of_none_stays_none() {
    for hold_ms in [None, Some(1.0)] {
        let mut s = Setup::init(
            Options {
                hold_ms,
                ..Options::default()
            },
            2,
        );
        s.history(0, Some(0), false, None); // its probe may offer two drafts every round, but none pays now
        s.chain(0, &[], 0.01);
        s.history(1, Some(3), false, Some(2.7));
        s.chain(1, &[0.95, 0.9, 0.85, 0.8], 0.75);
        for _ in 0..12 {
            assert_eq!(s.budgets(), [0, 4]);
        }
    }
    let mut gone = Setup::init(
        Options {
            hold_ms: Some(1.0),
            ..Options::default()
        },
        1,
    );
    gone.history(0, Some(3), false, Some(2.7)); // a positive grant is no claim on rows that no longer pay
    gone.chain(0, &[], 0.01);
    assert_eq!(gone.budgets(), [0]);
}

/// Upstream: `granted_reservation_test.zig:114  test "a hold is priced at the
/// rows and drafts reserved now, not at its last grant's"`.
#[test]
fn a_hold_is_priced_at_the_rows_and_drafts_reserved_now() {
    struct Case {
        granted: u32,
        gain: f64,
        chain: &'static [f64],
        reserved: i64,
        kept: i64,
    }
    let cases = [
        // a rich grant, but only one draft pays now: 1.5 expected tokens in 39 ms lose to 1 in 18
        Case {
            granted: 4,
            gain: 3.6,
            chain: &[0.5, 0.05, 0.05, 0.05, 0.05],
            reserved: 1,
            kept: 0,
        },
        // a poor grant, but its two drafts pay now: 2.85 expected tokens in 40 ms beat 1 in 18
        Case {
            granted: 2,
            gain: 0.1,
            chain: &[0.95, 0.9, 0.85],
            reserved: 3,
            kept: 3,
        },
    ];
    for c in cases {
        let mut plain = Setup::init(Options::default(), 1);
        plain.history(0, Some(c.granted), false, Some(c.gain));
        plain.chain(0, c.chain, 0.05);
        assert_eq!(plain.budgets(), [c.reserved]); // no hold price: the reservation itself
        let mut priced = Setup::init(
            Options {
                hold_ms: Some(20.0),
                ..Options::default()
            },
            1,
        );
        priced.history(0, Some(c.granted), false, Some(c.gain));
        priced.chain(0, c.chain, 0.05);
        assert_eq!(priced.budgets(), [c.kept]);
    }
}

/// Upstream: `granted_reservation_test.zig:139  test "a probe after a grant
/// of none keeps its hold only while its reservation is positive"`.
#[test]
fn a_probe_after_a_grant_of_none_keeps_its_hold_only_while_positive() {
    for chance in [0.9, 0.01] {
        let mut s = Setup::init(
            Options {
                hold_ms: Some(1000.0),
                ..Options::default()
            },
            1,
        ); // far too dear for any granted hold to pay
        s.history(0, Some(0), false, None);
        s.chain(0, &[], chance);
        let probe: i64 = if chance > 0.5 { 2 } else { 0 }; // two drafts, the depth rule's slack past a grant of none
        assert_eq!(s.budgets(), [probe]);
    }
}

/// Upstream: `granted_reservation_test.zig:151  test "a historical zero grant
/// consumes one probe tick per round at the configured interval"`.
#[test]
fn a_historical_zero_grant_consumes_one_probe_tick_per_round_at_the_interval() {
    let mut s = Setup::init(
        Options {
            plain_guard: true,
            hold_ms: Some(1000.0),
            ..Options::default()
        },
        1,
    );
    s.e.rule.k.depth_probe_every = 5;
    s.history(0, Some(0), false, None);
    s.chain(0, &[], 0.9);
    for round in 1..13 {
        let probe: i64 = if round == 5 { 2 } else { 0 };
        assert_eq!(s.budgets(), [probe]);
    }
}

/// Upstream: `granted_reservation_test.zig:164  test "the shared hold's cap is
/// cut over the depths reserved now"`.
#[test]
fn the_shared_holds_cap_is_cut_over_the_depths_reserved_now() {
    let mut s = Setup::init(
        Options {
            batch_rows: 8,
            ..Options::default()
        },
        3,
    ); // three blocks of the deepest stream's three drafts would not fit eight rows
    s.chain(0, &[0.95, 0.9, 0.85], 0.1);
    s.chain(1, &[0.8], 0.1);
    s.chain(2, &[0.7], 0.1);
    assert_eq!(s.budgets(), [2, 1, 1]);
}

/// Upstream: `granted_reservation_test.zig:174  test "the drafter's own
/// chances decide a bounded reservation, not the generic rates"`.
#[test]
fn the_drafters_own_chances_decide_a_bounded_reservation_not_the_generic_rates() {
    let mut s = Setup::init(Options::default(), 1);
    // @memset(try s.e.rule.rates(win.who(&s.streams[0])), 0.95)
    let ptr = &mut *s.streams[0] as *mut Stream<'static>;
    // Safety: the stream is boxed and live for the call; `rates` only seeds
    // its depth state and returns that slice.
    let who = unsafe { windows::who(ptr) };
    s.e.rule.rates(who).unwrap();
    s.streams[0].depth.as_mut().unwrap().p.fill(0.95);
    s.history(0, Some(6), false, None);
    s.chain(0, &[0.9, 0.3, 0.05, 0.04, 0.03, 0.02], 0.01); // a second draft this seldom landing, then none
    assert_eq!(s.budgets(), [2]);
}

struct AskProposer {
    calls: Rc<Cell<usize>>,
}

impl Proposer for AskProposer {
    fn propose(&mut self, _context: &[u32], _max_draft: i64) -> Result<&[u32], Error> {
        let n = self.calls.get() + 1;
        self.calls.set(n);
        Ok(if n == 1 { &CODE } else { &[] })
    }

    fn last_match(&self) -> i64 {
        32
    }

    fn priced(&self) -> bool {
        true
    }

    fn observe(&mut self, _proposed: i64, _accepted: i64) {}
}

/// Upstream: `granted_reservation_test.zig:198  test "a stateful copy proposer
/// is asked once a round, and its copy takes the round's hold"`.
#[test]
fn a_stateful_copy_proposer_is_asked_once_a_round_and_its_copy_takes_the_hold() {
    for legacy in [false, true] {
        let mut s = Setup::init(
            Options {
                legacy,
                ..Options::default()
            },
            2,
        );
        let calls = Rc::new(Cell::new(0usize));
        s.streams[0].proposer = Some(Box::new(AskProposer {
            calls: Rc::clone(&calls),
        }));
        let out = s.budgets();
        assert_eq!(1, calls.get());
        assert_eq!(0, out[0]);
    }
}

struct ScriptedState {
    head: Rc<RefCell<FakeDrafter>>,
    watched: Option<usize>,
    log: Rc<RefCell<Vec<u32>>>,
    most: u32,
}

/// The drafter of drafted_test, pricing every held chain by 0.9 a draft and
/// holding each hold to the grant's bound. Upstream: `granted_reservation_test.zig:212`.
struct Scripted {
    state: Rc<RefCell<ScriptedState>>,
}

impl Drafter for Scripted {
    fn taps(&self) -> &[u32] {
        &[44, 47, 49]
    }

    fn facts(&self) -> Facts<'_> {
        self.state.borrow().head.borrow().facts_static()
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.state.borrow().head.borrow_mut().open(s)
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.state.borrow().head.borrow_mut().absorb(items)
    }

    /// A hold is at most the stream's last grant plus its slack (two after a
    /// grant of none), the deepest before any.
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        let (head, watched, log, most) = {
            let st = self.state.borrow();
            (Rc::clone(&st.head), st.watched, Rc::clone(&st.log), st.most)
        };
        for it in items {
            // Safety: the hold's stream is live under the crate invariants.
            let s = unsafe { &*it.stream };
            let bound: u32 = match s.granted {
                Some(0) => most.min(2),
                Some(g) => most.min(g + u32::from(!s.grant_short)),
                None => most,
            };
            assert!(it.depth <= bound);
            {
                let h = head.borrow();
                let history = h
                    .history_for_test(it.stream)
                    .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
                let end = (it.position - 1) as usize;
                assert_eq!(&s.context[..end], history);
            }
            if watched == Some(it.stream as usize) {
                log.borrow_mut().push(it.depth);
            }
        }
        head.borrow_mut().hold_legacy(items)
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        self.state.borrow().head.borrow_mut().held(streams, out)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.state.borrow().head.borrow_mut().release(s);
    }

    fn has_chances(&self) -> bool {
        true
    }

    fn chances(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        let head = Rc::clone(&self.state.borrow().head);
        let h = head.borrow();
        let Some(held) = h.held_len_for_test(s) else {
            return Ok(false);
        };
        if out.len() > held {
            return Err(Error::Backend("TooFewDrafts".into()));
        }
        let mut reach = 1.0f64;
        for o in out.iter_mut() {
            reach *= 0.9;
            *o = reach;
        }
        Ok(true)
    }
}

/// Forwards for up to 16 rows cost 1 ms; a row past them 1000 ms.
fn wall() -> Vec<Cost> {
    (1..=32)
        .map(|r| Cost {
            width: r,
            ms: if r <= 16 { 1.0 } else { 1000.0 },
        })
        .collect()
}

fn spec(seed: Option<u64>) -> Option<Sampling> {
    seed.map(|v| Sampling {
        seed: v,
        temperature: 1.0,
        top_p: 0.95,
        ..Sampling::default()
    })
}

const TOKENS: [u32; 3] = [7, 13, 29];

/// What a stream decodes one token a step, no drafter. Upstream: `granted_reservation_test.zig:269`.
fn plain_tokens(seed: Option<u64>) -> Vec<u32> {
    let costs = wall();
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            window_costs: &costs,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 16,
            lone_copies: false,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let cfg = Box::leak(Box::new(cfg));
    cfg.timed = false;
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    let mut s = Box::new(Stream::init(Spec {
        id: "plain",
        prompt: &TOKENS,
        drafts: false,
        sampling: spec(seed),
        ..Spec::new("plain", &TOKENS, 260)
    }));
    // Safety: boxed stream live until after the loop.
    unsafe { e.add_stream(&mut *s) }.unwrap();
    while e.active_count() > 0 {
        e.step().unwrap();
    }
    s.emitted().to_vec()
}

/// Upstream: `granted_reservation_test.zig:287  fn zeroThenPositive`.
#[allow(
    clippy::while_immutable_condition,
    reason = "Engine::step mutates the boxed streams through raw stream pointers"
)]
fn zero_then_positive(seed: Option<u64>) {
    let plain = plain_tokens(seed);
    let costs = wall();
    let strict = Strict::with_inner(Box::new(Fake::new()));
    let head = Rc::new(RefCell::new(FakeDrafter::with_facts(Facts {
        depth: 4,
        step_ms: 0.0,
        plain_guard: false,
        batched: true,
        chances: true,
        ..Facts::default()
    })));
    let log = Rc::new(RefCell::new(Vec::new()));
    let state = Rc::new(RefCell::new(ScriptedState {
        head: Rc::clone(&head),
        watched: None,
        log: Rc::clone(&log),
        most: 4,
    }));
    let scripted = Scripted {
        state: Rc::clone(&state),
    };
    let wrapped = Drafted::init(Box::new(strict), Box::new(scripted)).unwrap();
    let wrapped: &'static mut Drafted<'static> = Box::leak(Box::new(wrapped));
    let m = wrapped.facts(Model {
        exact_width: 16,
        window_costs: &costs,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 16,
        lone_copies: false,
        ..Model::default()
    });
    let mut cfg = Config::new(&m, 16, 15).unwrap();
    cfg.k.grant_slack = 1;
    cfg.k.short_slack = 0;
    cfg.k.draft_slack = 2;
    cfg.timed = false;
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, wrapped, clock);
    let mut streams: Vec<Box<Stream<'static>>> = (0..16usize)
        .map(|i| {
            Box::new(Stream::init(Spec {
                id: "wall",
                prompt: &TOKENS,
                sampling: spec(seed),
                ..Spec::new("wall", &TOKENS, if i == 0 { 260 } else { 180 })
            }))
        })
        .collect();
    for s in &mut streams {
        // Safety: boxed streams live and stay unmoved for the run.
        unsafe { e.add_stream(&mut **s) }.unwrap();
    }
    state.borrow_mut().watched = Some(&mut *streams[0] as *mut Stream<'static> as usize);
    // sixteen streams fill the 16 rows that cost 1 ms: every held draft is cut, and no hold is asked for after it
    let holds = head.borrow().holds;
    e.step().unwrap();
    assert_eq!(streams[0].granted, Some(0));
    assert_eq!(head.borrow().holds, holds);
    log.borrow_mut().clear();
    let mut skipped: usize = 0;
    while !streams[1].finished {
        let before = head.borrow().holds;
        let scored = head.borrow().proposed_absorbs;
        e.step().unwrap();
        if head.borrow().holds != before {
            continue;
        }
        assert_eq!(scored, head.borrow().proposed_absorbs); // a round without a hold computes no proposal either
        skipped += 1;
    }
    assert!(skipped >= 128);
    while e.active_count() > 0 {
        e.step().unwrap();
    }
    // once alone the stream's holds grow from the probe's two by a draft a round, as its grants verify whole
    assert!(log.borrow().starts_with(&[2, 3, 4]));
    assert_eq!(streams[0].emitted(), plain.as_slice());
    for s in &streams[1..] {
        assert_eq!(s.emitted(), &plain[..s.emitted().len()]);
    }
}

/// Upstream: `granted_reservation_test.zig:343  test "granted depths over a
/// zero-row interval: no hold or proposal while none fits, then a bounded
/// one, tokens as plain"`.
#[test]
fn granted_depths_over_a_zero_row_interval() {
    for seed in [None, Some(1234)] {
        zero_then_positive(seed);
    }
}
