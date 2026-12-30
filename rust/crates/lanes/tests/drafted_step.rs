//! A stepping target's prompt through the drafter wrapper: a step at a time,
//! each step's rows absorbed.
//!
//! Port of `zig/src/core/lanes/drafted_step_test.zig` (154 lines; 3 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Shared`, `SharedBackend`, `run`,
//! `base`). Labelled adaptations: the counted `open` wrapper is a `Drafter`
//! implementation over `Rc<RefCell<FakeDrafter>>`/`Rc<RefCell<Fake>>` instead
//! of a copied Zig vtable with a raw `*Fake`; `Error::Backend("PeerFailed")`
//! carries upstream's `error.PeerFailed`; `saved` is freed after the stream and
//! wrapper drop.

mod harness;

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::Backend;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::Config;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{CancelCheck, Reuse, Spec, Stream};
use tensorfold_lanes::Error;

use harness::{
    base, FakeDrafter, Mode, Shared, SharedBackend, LONG,
};

const P1: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const TAPS: [u32; 3] = [44, 47, 49];

/// FakeDrafter's open, counting opens that found the stream's target lane
/// already open (its cache, a pool lane's run).
struct Counted {
    head: Rc<RefCell<FakeDrafter>>,
    target: Rc<RefCell<Fake>>,
    opened_on_lane: Rc<Cell<u32>>,
}

impl Drafter for Counted {
    fn taps(&self) -> &[u32] {
        &TAPS
    }
    fn facts(&self) -> Facts<'_> {
        self.head.borrow().facts_static()
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        if self.target.borrow().lane_for_test(s).is_some() {
            self.opened_on_lane.set(self.opened_on_lane.get() + 1);
        }
        self.head.borrow_mut().open(s)
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.head.borrow_mut().absorb(items)
    }
    fn hold(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.head.borrow_mut().hold(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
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
        self.head.borrow_mut().release(s);
    }
    fn has_chances(&self) -> bool {
        self.head.borrow().has_chances()
    }
    fn chances(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        self.head.borrow_mut().chances(s, out)
    }
}

/// Upstream: `drafted_step_test.zig:30  test "a stepping target's prompt goes
/// in a step at a time through the wrapper: the drafter absorbs each step's
/// rows, the reply is the whole prefill's"`.
#[test]
fn a_stepping_targets_prompt_goes_in_a_step_at_a_time_through_the_wrapper() {
    let sampled = Sampling {
        seed: 5,
        temperature: 0.7,
        top_p: 0.95,
        ..Sampling::default()
    };
    let cases = [
        harness::Case {
            prompt: LONG,
            sampling: None,
            ..harness::Case::default()
        },
        harness::Case {
            prompt: P1,
            sampling: Some(sampled),
            ..harness::Case::default()
        },
    ];
    let whole = harness::run(&cases, Mode::Wrapped, false);
    let fake = Rc::new(RefCell::new(Fake::new()));
    {
        let mut t = fake.borrow_mut();
        t.prefill_chunks = 3;
        t.stepped();
    }
    let head = Rc::new(RefCell::new(FakeDrafter::default()));
    let opened_on_lane = Rc::new(Cell::new(0));
    let counted = Counted {
        head: head.clone(),
        target: fake.clone(),
        opened_on_lane: opened_on_lane.clone(),
    };
    let mut wrapped =
        Drafted::init(Box::new(SharedBackend(fake.clone())), Box::new(counted)).unwrap();
    assert!(wrapped.has_fill_step() && wrapped.reports_fill());
    let cfg = Config::new(&wrapped.facts(base()), 16, 15).unwrap();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut wrapped, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    for c in &cases {
        let lookup = SuffixLookup::new(Params {
            min_match: 4,
            ..Params::default()
        })
        .unwrap();
        let mut spec = Spec::new("s", c.prompt, c.max_new);
        spec.eos = &[96];
        spec.sampling = c.sampling;
        spec.proposer = Some(Box::new(lookup));
        streams.push(Box::new(Stream::init(spec)));
    }
    for s in &mut streams {
        let ptr = &mut **s as *mut Stream<'_>;
        let mut steps = 0usize;
        loop {
            // SAFETY: boxed, unmoved streams alive until the engine drops.
            let done = unsafe { engine.fill_stream(ptr, steps == 0, 0) }.unwrap();
            if done {
                break;
            }
            steps += 1;
        }
        assert_eq!(2, steps); // three steps: two not done, then the open
    }
    assert_eq!(2, head.borrow().opens);
    // each opened after the target's first step: its lane exists
    assert_eq!(2, opened_on_lane.get());
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    for (want, s) in whole.tokens.iter().zip(&streams) {
        assert_eq!(want.as_slice(), s.emitted());
    }
}

struct Stop {
    flag: Rc<Cell<bool>>,
}

impl CancelCheck for Stop {
    fn is_cancelled(&mut self) -> bool {
        self.flag.get()
    }
}

/// A restored prompt of `restored` rows stepped through the wrapper; with
/// `cancel`, cancelled after its second step.
fn restored_steps(restored: u32, cancel: bool) {
    let fake = Rc::new(RefCell::new(Fake::new()));
    {
        let mut t = fake.borrow_mut();
        t.prefill_chunks = 4;
        t.stepped();
    }
    let mut early = Stream::init(Spec {
        eos: &[96],
        ..Spec::new("early", &LONG[..restored as usize], 1)
    });
    {
        let mut t = fake.borrow_mut();
        t.prefill(&mut early).unwrap();
    }
    // SAFETY: the early stream is live and the fake owns its own saved copy.
    let saved = unsafe { fake.borrow_mut().save_for_test(&mut early, restored) }.unwrap();
    fake.borrow_mut().release(&mut early);
    let shared = Shared::new(FakeDrafter::default());
    let head = shared.inner();
    let mut wrapped =
        Drafted::init(Box::new(SharedBackend(fake.clone())), Box::new(shared)).unwrap();
    let cfg = Config::new(&wrapped.facts(base()), 16, 15).unwrap();
    let stop = Rc::new(Cell::new(false));
    let lookup = SuffixLookup::new(Params {
        min_match: 4,
        ..Params::default()
    })
    .unwrap();
    let mut spec = Spec::new("s", LONG, 8);
    spec.eos = &[96];
    spec.proposer = Some(Box::new(lookup));
    spec.reuse = Reuse {
        saved: saved as *mut c_void,
        at: restored,
        ..Reuse::default()
    };
    spec.cancel_check = Some(Box::new(Stop {
        flag: stop.clone(),
    }));
    let mut clock = FixedClock::default();
    let mut s = Stream::init(spec);
    let mut steps = 0usize;
    let mut cancelled = false;
    {
        let mut engine = Engine::init(&cfg, &mut wrapped, &mut clock);
        let ptr = &mut s as *mut Stream<'_>;
        loop {
            if cancel && steps == 2 {
                stop.set(true);
                // SAFETY: local live stream, never moved.
                assert_eq!(Err(Error::Cancelled), unsafe { engine.fill_stream(ptr, false, 0) });
                cancelled = true;
                break;
            }
            // SAFETY: local live stream, never moved.
            if unsafe { engine.fill_stream(ptr, steps == 0, 0) }.unwrap() {
                break;
            }
            steps += 1;
        }
        if !cancelled {
            assert_eq!(3, steps);
            while engine.active_count() > 0 {
                engine.step().unwrap();
            }
        }
    }
    drop(s);
    drop(wrapped);
    let _ = &head;
    // SAFETY: the saved boxed Vec came from Fake::save_for_test and is no
    // longer referenced by the dropped stream/fake.
    drop(unsafe { Box::from_raw(saved) });
}

/// Upstream: `drafted_step_test.zig:117  test "a restored prompt stepped
/// through the wrapper: partial and whole restores finish, a cancel after step
/// 2 ends cleanly"`.
#[test]
fn a_restored_prompt_stepped_through_the_wrapper_partial_and_whole_restores_finish_and_cancel_is_clean() {
    restored_steps(8, false);
    restored_steps(LONG.len() as u32, false);
    restored_steps(8, true);
    restored_steps(LONG.len() as u32, true);
}

/// Upstream: `drafted_step_test.zig:124  test "a drafted backend forwards
/// optional prompt cancellation and its failure before release"`.
#[test]
fn a_drafted_backend_forwards_optional_prompt_cancellation_and_its_failure_before_release() {
    for stepped in [false, true] {
        for enabled in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let fake = Rc::new(RefCell::new(Fake::new()));
            {
                let mut t = fake.borrow_mut();
                if stepped {
                    t.stepped();
                }
                if enabled {
                    let c = calls.clone();
                    t.cancel_prefill_hook = Some(Box::new(move |_s| {
                        c.fetch_add(1, Ordering::SeqCst);
                        Err(Error::Backend("PeerFailed".into()))
                    }));
                }
            }
            let shared = Shared::new(FakeDrafter::default());
            let head = shared.inner();
            let mut wrapped =
                Drafted::init(Box::new(SharedBackend(fake.clone())), Box::new(shared)).unwrap();
            assert_eq!(enabled, wrapped.has_cancel_prefill());
            let mut s = Stream::init(Spec::new("cancel", P1, 8));
            if enabled {
                assert_eq!(
                    Err(Error::Backend("PeerFailed".into())),
                    wrapped.cancel_prefill(&mut s)
                );
            }
            assert_eq!(usize::from(enabled), calls.load(Ordering::SeqCst));
            assert_eq!(0, fake.borrow().lanes_count());
            assert_eq!(0, head.borrow().releases);
        }
    }
}
