//! A drafter that prices its chains (Facts.chances): verify rows go by its
//! chances and replies stay one-token decode.
//!
//! Port of `zig/src/core/lanes/drafted_chances_test.zig` (284 lines; 6 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Strict`, `base`, `LONG`).
//! Labelled adaptations: `Priced` is a Rust `Drafter` over
//! `Rc<RefCell<FakeDrafter>>` tracking each stream's open lane, hold position
//! and held length (upstream reads `head.lanes.getPtr`); `Seen` is the
//! harness `Strict.verify_windows_hook` (rows/ragged are preserved by
//! `Drafted::verify`'s held-to-host conversion); `TooFewDrafts`/`NoHold` map
//! to `Error::Backend(name)`; the run's `slack` global is thread-local so
//! parallel Rust tests stay isolated; `Head` selects sure/unsure constants.

mod harness;

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::rc::Rc;

use harness::{base, FakeDrafter, Strict, LONG};
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::Config;
use tensorfold_lanes::depth::{Probe, Rule, State, Who};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::table::Table;
use tensorfold_lanes::Error;

const P1: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

thread_local! {
    static SLACK: Cell<u32> = const { Cell::new(0) };
}

/// drafted_test's drafter with a chance for each held draft: `sure` where its
/// guess is right, `unsure` where wrong.
struct Priced {
    head: Rc<RefCell<FakeDrafter>>,
    sure: f64,
    unsure: f64,
    at: HashMap<usize, u64>,
    opened: HashSet<usize>,
    held_len: HashMap<usize, usize>,
    asked: Rc<Cell<u32>>,
}

impl Drafter for Priced {
    fn taps(&self) -> &[u32] {
        &[44, 47, 49]
    }
    fn facts(&self) -> Facts<'_> {
        self.head.borrow().facts_static()
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.head.borrow_mut().open(s)?;
        self.opened.insert(s as usize);
        Ok(())
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.head.borrow_mut().absorb(items)
    }
    fn hold(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.hold_legacy(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        for it in items {
            self.at.insert(it.stream as usize, it.position);
            self.held_len.insert(it.stream as usize, it.depth as usize);
        }
        self.head.borrow_mut().hold_legacy(items)
    }
    fn held(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.head.borrow_mut().held(streams, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        let key = s as usize;
        self.at.remove(&key);
        self.opened.remove(&key);
        self.held_len.remove(&key);
        self.head.borrow_mut().release(s);
    }
    fn has_chances(&self) -> bool {
        true
    }
    /// The running product along the chain, as the DSpark confidence head's
    /// survivals are.
    fn chances(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        let key = s as usize;
        if !self.opened.contains(&key) {
            return Ok(false);
        }
        let held = self.held_len.get(&key).copied().unwrap_or(0);
        if out.len() > held {
            return Err(Error::Backend("TooFewDrafts".into()));
        }
        let Some(position) = self.at.get(&key).copied() else {
            return Err(Error::Backend("NoHold".into()));
        };
        self.asked.set(self.asked.get() + 1);
        let mut reach = 1.0f64;
        for (j, o) in out.iter_mut().enumerate() {
            let at = position + j as u64;
            let factor = if (at
                .wrapping_mul(2654435761)
                .wrapping_add(j as u64))
                % 5
                == 0
            {
                self.unsure
            } else {
                self.sure
            };
            reach *= factor;
            *o = reach;
        }
        Ok(true)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Head {
    Flat,
    Knows,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SeenState {
    ragged: u32,
    rows: u64,
}

struct Run {
    tokens: Vec<Vec<u32>>,
    drafted: u64,
    asked: u32,
    ragged: u32,
    rows: u64,
}

/// Each prompt decoded together (one stream: alone); `floor` null: the chances
/// price rows, else a fixed window.
fn run(prompts: &[&[u32]], drafts: bool, floor: Option<f64>, head: Head) -> Run {
    let slack = SLACK.with(Cell::get);
    let head_rc = Rc::new(RefCell::new(FakeDrafter::with_facts(Facts {
        depth: 9,
        step_ms: 0.5,
        batched: true,
        chances: true,
        confidence_floor: floor,
        slack,
        ..Facts::default()
    })));
    let asked = Rc::new(Cell::new(0));
    let (sure, unsure) = match head {
        Head::Flat => (0.7, 0.7),
        Head::Knows => (0.95, 0.05),
    };
    let priced = Priced {
        head: head_rc.clone(),
        sure,
        unsure,
        at: HashMap::new(),
        opened: HashSet::new(),
        held_len: HashMap::new(),
        asked: asked.clone(),
    };
    let seen = Rc::new(RefCell::new(SeenState {
        ragged: 0,
        rows: 0,
    }));
    let seen_hook = seen.clone();
    let mut strict = Strict::with_inner(Box::new(Fake::new()));
    strict.verify_windows_hook = Some(Box::new(move |windows: &[tensorfold_lanes::backend::Window<'_>]| {
        let mut s = seen_hook.borrow_mut();
        for w in windows {
            s.rows += w.rows() as u64;
            if w.rows() != windows[0].rows() {
                s.ragged += 1;
                break;
            }
        }
    }));
    let wrapped = Drafted::init(Box::new(strict), Box::new(priced)).unwrap();
    let m = if drafts {
        wrapped.facts(base())
    } else {
        base()
    };
    let cfg = Config::new(&m, 16, 15).unwrap();
    let (tokens, drafted) = {
        #[allow(clippy::large_enum_variant)]
        enum Under<'a> {
            Plain(Fake),
            Wrapped(Drafted<'a>),
        }
        impl Under<'_> {
            fn backend(&mut self) -> &mut dyn tensorfold_lanes::backend::Backend {
                match self {
                    Under::Plain(f) => f,
                    Under::Wrapped(d) => d,
                }
            }
        }
        let mut under = if drafts {
            Under::Wrapped(wrapped)
        } else {
            Under::Plain(Fake::new())
        };
        let mut clock = FixedClock::default();
        let mut engine = Engine::init(&cfg, under.backend(), &mut clock);
        let mut streams: Vec<Box<Stream<'_>>> = prompts
            .iter()
            .map(|prompt| {
                let mut spec = Spec::new("s", prompt, 48);
                spec.eos = &[96];
                spec.drafts = drafts;
                Box::new(Stream::init(spec))
            })
            .collect();
        for s in &mut streams {
            let ptr = &mut **s as *mut Stream<'_>;
            // SAFETY: boxed, unmoved streams alive until the engine drops.
            unsafe { engine.add_stream(ptr) }.unwrap();
        }
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        let tokens = streams
            .iter()
            .map(|s| s.emitted().to_vec())
            .collect::<Vec<_>>();
        let drafted: u64 = streams.iter().map(|s| s.drafted).sum();
        (tokens, drafted)
    };
    let seen_state = *seen.borrow();
    Run {
        tokens,
        drafted,
        asked: asked.get(),
        ragged: seen_state.ragged,
        rows: seen_state.rows,
    }
}

fn expect_same(a: &Run, b: &Run, n: usize) {
    for i in 0..n {
        assert_eq!(a.tokens[i], b.tokens[i]);
    }
}

/// `n` streams of unequal prompts, each a prefix of drafted_test's long prompt.
fn unequal(n: usize) -> Vec<&'static [u32]> {
    (0..n).map(|i| &LONG[..11 + i]).collect()
}

/// Upstream: `drafted_chances_test.zig:156  test "a drafter's chances price
/// its chain's rows, and drafted replies equal one-token decode alone and
/// shared"`.
#[test]
fn a_drafters_chances_price_its_chains_rows_and_drafted_replies_equal_one_token_decode() {
    let sets: Vec<Vec<&'static [u32]>> = vec![vec![P1], vec![P1, LONG, P1]];
    for ps in sets {
        let plain = run(&ps, false, None, Head::Flat);
        let priced = run(&ps, true, None, Head::Flat);
        expect_same(&plain, &priced, ps.len());
        assert!(priced.asked > 0 && priced.drafted > 0); // the window allocator read the chances
        let fixed = run(&ps, true, Some(0.0), Head::Flat);
        expect_same(&plain, &fixed, ps.len());
        assert!(fixed.drafted > priced.drafted); // a fixed window verifies every draft the rows fit
    }
}

/// Upstream: `drafted_chances_test.zig:169  test "at 1, 4 and 8 streams the
/// scheduled and the fixed verify equal one-token decode; shared rounds are
/// ragged"`.
#[test]
fn at_1_4_and_8_streams_the_scheduled_and_fixed_verify_equal_one_token_decode_and_shared_rounds_are_ragged() {
    for n in [1usize, 4, 8] {
        let ps = unequal(n);
        let plain = run(&ps, false, None, Head::Flat);
        let scheduled = run(&ps, true, None, Head::Knows);
        expect_same(&plain, &scheduled, n);
        let fixed = run(&ps, true, Some(0.0), Head::Knows);
        expect_same(&plain, &fixed, n);
        assert!(scheduled.asked > 0 && scheduled.drafted > 0);
        // a confident head's survivals cut each stream's chain where its guess
        // goes wrong: fewer rows verified
        assert!(scheduled.rows < fixed.rows);
        if n > 1 {
            assert!(scheduled.ragged > 0); // streams' verify lengths differ within a round
        }
    }
}

/// Upstream: `drafted_chances_test.zig:185  test "the drafter's chances reach
/// the lane facts: rows by chances and holds by grants, or a fixed window"`.
#[test]
fn the_drafters_chances_reach_the_lane_facts_rows_by_chances_and_holds_by_grants_or_a_fixed_window() {
    let head = Rc::new(RefCell::new(FakeDrafter::with_facts(Facts {
        depth: 9,
        step_ms: 0.5,
        chances: true,
        ..Facts::default()
    })));
    let priced = Priced {
        head: head.clone(),
        sure: 0.7,
        unsure: 0.7,
        at: HashMap::new(),
        opened: HashSet::new(),
        held_len: HashMap::new(),
        asked: Rc::new(Cell::new(0)),
    };
    let wrapped = Drafted::init(Box::new(Fake::new()), Box::new(priced)).unwrap();
    let m = wrapped.facts(base());
    assert!(m.draft_probabilities && m.granted_depth && m.draft_confidence.is_none());
    let cfg = Config::new(&m, 16, 15).unwrap();
    assert_eq!(2, cfg.k.draft_slack); // the depth rule's own
    assert!(cfg.k.grant_slack == 1 && cfg.k.short_slack == 0); // a granted width's own
    head.borrow_mut().facts_mut().slack = 1;
    let one = Config::new(&wrapped.facts(base()), 16, 15).unwrap();
    assert_eq!(1, one.k.draft_slack); // a drafter's own slack past its grant
    assert!(one.k.grant_slack == 1 && one.k.short_slack == 1); // short or not
    head.borrow_mut().facts_mut().confidence_floor = Some(0.0);
    let f = wrapped.facts(base());
    assert!(!f.draft_probabilities && !f.granted_depth && f.draft_confidence == Some(0.0));
    head.borrow_mut().facts_mut().chances = false;
    let none = wrapped.facts(base());
    assert!(!none.draft_probabilities && none.draft_confidence.is_none());
}

fn no_copy(_: *mut c_void, _: *mut Who) -> bool {
    false
}

/// Upstream: `drafted_chances_test.zig:211  test "a granted depth: the deepest
/// chain first, then the grant plus its slack, and after a grant of none a
/// probe"`.
#[test]
fn a_granted_depth_the_deepest_chain_first_then_the_grant_plus_its_slack_and_after_none_a_probe() {
    let empty = Table::new();
    let mut rule = Rule::new(
        Default::default(),
        &[0.8],
        9,
        &empty,
        &empty,
        0.5,
        true,
        true,
        32,
    );
    rule.granted_depth = true;
    let mut st: Option<State> = None;
    let mut unused: u8 = 0;
    let probe = Probe {
        ptr: &mut unused as *mut u8 as *mut c_void,
        copy: no_copy,
    };
    let mut who = Who {
        state: &mut st as *mut Option<State>,
        sampled: false,
        draft_room: 100,
        finished: false,
        forced: false,
        granted: None,
        gain: None,
        grant_short: false,
        lone: false,
        stream: None,
    };
    assert_eq!(9, rule.head_depth(&who, None, probe).unwrap());
    who.granted = Some(3);
    assert_eq!(4, rule.head_depth(&who, None, probe).unwrap()); // every held draft granted: one more
    who.grant_short = true;
    assert_eq!(3, rule.head_depth(&who, None, probe).unwrap()); // drafts left unverified: the grant
    who.grant_short = false;
    who.granted = Some(8);
    assert_eq!(9, rule.head_depth(&who, None, probe).unwrap());
    rule.k.grant_slack = 2; // a drafter's slack sets both
    rule.k.short_slack = 2;
    who.grant_short = true;
    who.granted = Some(3);
    assert_eq!(5, rule.head_depth(&who, None, probe).unwrap());
    who.granted = Some(0);
    let mut drafted = 0usize;
    for _ in 0..8 {
        drafted += usize::from(rule.head_depth(&who, None, probe).unwrap() > 0);
    }
    assert_eq!(1, drafted); // one probe of draft_slack drafts in the first eight rounds
}

/// Upstream: `drafted_chances_test.zig:244  test "chance-priced holds preserve
/// one-token replies across stream counts and slack choices"`.
#[test]
fn chance_priced_holds_preserve_one_token_replies_across_stream_counts_and_slack_choices() {
    for n in [1usize, 4, 8] {
        let ps = unequal(n);
        let plain = run(&ps, false, None, Head::Flat);
        for head in [Head::Flat, Head::Knows] {
            SLACK.with(|s| s.set(0));
            let narrow = run(&ps, true, None, head);
            SLACK.with(|s| s.set(2));
            let two = run(&ps, true, None, head);
            SLACK.with(|s| s.set(9));
            let whole = run(&ps, true, None, head);
            expect_same(&plain, &narrow, n);
            expect_same(&plain, &two, n);
            expect_same(&plain, &whole, n);
            assert!(narrow.drafted > 0);
        }
    }
    SLACK.with(|s| s.set(0));
}

fn changing(ptr: *mut c_void, _: *mut Who) -> bool {
    // SAFETY: the probe's ptr is this test's `calls` counter.
    let calls = unsafe { &mut *(ptr as *mut usize) };
    *calls += 1;
    *calls > 1
}

/// Upstream: `drafted_chances_test.zig:265  test "hold budgeting queries a
/// stateful copy proposer once for a granted depth"`.
#[test]
fn hold_budgeting_queries_a_stateful_copy_proposer_once_for_a_granted_depth() {
    let empty = Table::new();
    let mut rule = Rule::new(
        Default::default(),
        &[0.8],
        9,
        &empty,
        &empty,
        1.0,
        true,
        true,
        32,
    );
    rule.granted_depth = true;
    let mut state: Option<State> = None;
    let whos = [Who {
        state: &mut state as *mut Option<State>,
        sampled: false,
        draft_room: 64,
        finished: false,
        forced: false,
        granted: Some(1),
        gain: None,
        grant_short: false,
        lone: false,
        stream: None,
    }];
    let mut calls = 0usize;
    let probe = Probe {
        ptr: &mut calls as *mut usize as *mut c_void,
        copy: changing,
    };
    let mut out = [0i64; 1];
    rule.budgets(&whos, probe, false, &mut out).unwrap();
    assert_eq!(1, calls);
    assert_eq!(2, out[0]);
}

