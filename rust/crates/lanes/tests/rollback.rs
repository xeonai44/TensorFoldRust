//! Rollback conformance (#2138): heads landing no draft, some or all, and
//! cancels at each boundary, against fresh runs.
//!
//! Port of `zig/src/core/lanes/rollback_test.zig` (308 lines; 4 walks).
//! Labelled adaptations: upstream's `Rig` holds the engine and the fake by
//! value with C-style pointers; the port leaks boxed `Config`/backend/clock
//! for the engine's `'static` borrow and reclaims them in `Rig::drop`, while
//! the fake is shared through `harness::SharedBackend` (`Rc<RefCell<Fake>>`)
//! so its lanes/counters stay readable between steps; `SuffixLookupProposer`
//! is boxed inside `Spec.proposer`; `CancelCheck` is the `Asks` trait impl
//! over `Rc<Cell<usize>>`; `Fake::cache`/`digest` are `lane_for_test` and
//! core Wyhash seed `0x2138` over native-endian rows (fake.zig:537-545);
//! `engine_test.zig`'s `model`/p1/p2 are local.

mod harness;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use harness::SharedBackend;
use tensorfold_core::wyhash::Wyhash;
use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{CancelCheck, Reason, Spec, Stream};

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
const P3: [u32; 10] = [6, 2, 8, 3, 1, 8, 5, 3, 0, 7];

/// `Fake.head_accepts` past any depth: every draft is the target's own.
const EVERY: usize = 1000;
const SAMPLED: Sampling = Sampling {
    seed: 9,
    temperature: 0.8,
    top_k: 0,
    top_p: 0.95,
    min_p: 0.0,
};
const OTHER: Sampling = Sampling {
    seed: 17,
    temperature: 1.0,
    top_k: 0,
    top_p: 0.9,
    min_p: 0.0,
};

/// `engine_test.zig:95  pub fn modelWith(true)`.
fn model() -> Config {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap()
}

#[derive(Clone, Copy)]
struct Req {
    prompt: &'static [u32],
    max_new: u32,
    sampling: Option<Sampling>,
    drafts: bool,
    /// `Asks.at` when set (the host cancels at the `at`-th ask).
    cancel_at: Option<usize>,
}

impl Req {
    fn new(prompt: &'static [u32]) -> Req {
        Req {
            prompt,
            max_new: 40,
            sampling: None,
            drafts: true,
            cancel_at: None,
        }
    }
}

/// The fake target's one-token decode after `q.prompt`, to `q.max_new` tokens
/// or eos 96: the fresh plain reply (rollback_test.zig:31 decode).
fn decode(q: &Req) -> Vec<u32> {
    let mut h: Vec<u32> = q.prompt.to_vec();
    while h.len() - q.prompt.len() < q.max_new as usize {
        let t = fake::next(&h, q.sampling, h.len() as u64);
        h.push(t);
        if t == 96 {
            break;
        }
    }
    h[q.prompt.len()..].to_vec()
}

fn digest(rows: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(rows.len() * 4);
    for row in rows {
        bytes.extend_from_slice(&row.to_ne_bytes());
    }
    Wyhash::hash(0x2138, &bytes)
}

fn expect_fresh(q: &Req, s: *const Stream<'_>) {
    // SAFETY: the stream pointer is a live boxed stream in the rig.
    let got = unsafe { &*s }.emitted();
    assert_eq!(decode(q), got);
}

/// The count-asking cancel check (rollback_test.zig:241 Asks).
struct Asks {
    n: Rc<Cell<usize>>,
    at: usize,
}

impl CancelCheck for Asks {
    fn is_cancelled(&mut self) -> bool {
        let n = self.n.get() + 1;
        self.n.set(n);
        n >= self.at
    }
}

/// One engine over the fake target, its stream slots reused in place as a
/// host reuses its jobs' memory (rollback_test.zig:51 Rig).
struct Rig {
    engine: Option<Engine<'static>>,
    target: Rc<RefCell<Fake>>,
    cfg: *mut Config,
    backend: *mut SharedBackend<Fake>,
    clock: *mut FixedClock,
    streams: [Option<Box<Stream<'static>>>; 3],
    asks: [Option<Rc<Cell<usize>>>; 3],
    used: [bool; 3],
    /// A stream part way through its stepped prompt pass: a cache, not yet live.
    filling: Option<usize>,
}

impl Rig {
    fn create(accepts: Option<usize>, chunks: usize, stepped: bool) -> Rig {
        let cfg = Box::leak(Box::new(model()));
        let target = Rc::new(RefCell::new(Fake::new()));
        {
            let mut t = target.borrow_mut();
            t.head_accepts = accepts;
            t.prefill_chunks = chunks;
            if stepped {
                t.stepped();
            }
        }
        let backend = Box::leak(Box::new(SharedBackend(Rc::clone(&target))));
        let clock = Box::leak(Box::new(FixedClock::default()));
        let cfg_ptr: *mut Config = &mut *cfg;
        let backend_ptr: *mut SharedBackend<Fake> = &mut *backend;
        let clock_ptr: *mut FixedClock = &mut *clock;
        let engine = Engine::init(cfg, backend, clock);
        Rig {
            engine: Some(engine),
            target,
            cfg: cfg_ptr,
            backend: backend_ptr,
            clock: clock_ptr,
            streams: [None, None, None],
            asks: [None, None, None],
            used: [false; 3],
            filling: None,
        }
    }

    fn engine(&mut self) -> &mut Engine<'static> {
        self.engine.as_mut().expect("the engine is alive")
    }

    /// Slot `i` holding a new stream for `q` (no copies: every draft is the
    /// head's) (rollback_test.zig:88 open).
    fn open(&mut self, i: usize, q: &Req) -> *mut Stream<'static> {
        if self.used[i] {
            self.streams[i] = None;
            self.asks[i] = None;
            self.used[i] = false;
        }
        let lookup = SuffixLookup::new(Params {
            min_match: 1000,
            ..Params::default()
        })
        .unwrap();
        let asks = q.cancel_at.map(|_| Rc::new(Cell::new(0usize)));
        let mut spec = Spec::new("s", q.prompt, q.max_new);
        spec.eos = &[96];
        spec.sampling = q.sampling;
        spec.drafts = q.drafts;
        spec.proposer = Some(Box::new(lookup));
        if let (Some(at), Some(n)) = (q.cancel_at, &asks) {
            spec.cancel_check = Some(Box::new(Asks {
                n: Rc::clone(n),
                at,
            }));
        }
        let stream = Box::new(Stream::init(spec));
        let ptr = &*stream as *const Stream<'static> as *mut Stream<'static>;
        self.streams[i] = Some(stream);
        self.asks[i] = asks;
        self.used[i] = true;
        ptr
    }

    fn step(&mut self) {
        self.engine().step().unwrap();
        self.expect_states();
    }

    fn finish(&mut self) -> usize {
        let mut n: usize = 0;
        while self.engine().active_count() > 0 {
            self.step();
            n += 1;
        }
        n
    }

    /// One cache a live stream, its digest a fresh run's: the prompt and
    /// committed tokens, the pending one fed or not
    /// (rollback_test.zig:121 expectStates).
    fn expect_states(&self) {
        let engine = self.engine.as_ref().unwrap();
        let target = self.target.borrow();
        let partial: usize = if let Some(idx) = self.filling {
            let Some(stream) = &self.streams[idx] else {
                panic!("NoLane");
            };
            usize::from(target.lane_for_test(&**stream).is_some())
        } else {
            0
        };
        assert_eq!(engine.live.len() + partial, target.lanes_count());
        for &s in &engine.live {
            // SAFETY: every live entry is a live boxed stream.
            let rows = target.lane_for_test(s).expect("NoLane").history.to_vec();
            let fresh = unsafe { &(*s).context };
            assert!(rows.len() == fresh.len() || rows.len() + 1 == fresh.len());
            assert_eq!(digest(&fresh[..rows.len()]), digest(&rows));
        }
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        drop(self.engine.take());
        // SAFETY: the engine (which borrowed these boxed values for 'static)
        // is dropped above; each pointer came from Box::leak here and is
        // reclaimed once.
        unsafe {
            drop(Box::from_raw(self.cfg));
            drop(Box::from_raw(self.backend));
            drop(Box::from_raw(self.clock));
        }
    }
}

struct Run {
    tokens: Vec<u32>,
    drafted: u64,
    accepted: u64,
}

/// Upstream: `rollback_test.zig:131  fn run`.
fn run(accepts: Option<usize>, reqs: &[Req]) -> Vec<Run> {
    let mut rig = Rig::create(accepts, 0, false);
    for (i, q) in reqs.iter().enumerate() {
        let ptr = rig.open(i, q);
        // SAFETY: boxed, unmoved streams alive until released.
        unsafe { rig.engine().add_stream(ptr) }.unwrap();
    }
    rig.expect_states();
    rig.finish();
    rig.streams
        .iter()
        .take(reqs.len())
        .map(|slot| {
            let s = slot.as_ref().unwrap();
            Run {
                tokens: s.emitted().to_vec(),
                drafted: s.drafted,
                accepted: s.accepted,
            }
        })
        .collect()
}

/// Upstream: `rollback_test.zig:154  test "rollback: heads landing no draft,
/// some or all commit the one-token decode, alone and shared, greedy and
/// sampled"`.
#[test]
fn heads_landing_no_draft_some_or_all_commit_the_one_token_decode() {
    for k in [Some(0), Some(1), Some(2), Some(EVERY), None] {
        for smp in [None, Some(SAMPLED)] {
            let a = Req {
                sampling: smp,
                ..Req::new(&P1)
            };
            let layouts: [Vec<Req>; 3] = [
                vec![a],
                vec![
                    a,
                    Req {
                        prompt: &P2,
                        sampling: Some(OTHER),
                        max_new: 30,
                        ..Req::new(&P2)
                    },
                ],
                vec![
                    Req {
                        prompt: &P2,
                        drafts: false,
                        max_new: 30,
                        ..Req::new(&P2)
                    },
                    a,
                ],
            ];
            for reqs in &layouts {
                let got = run(k, reqs);
                for (q, g) in reqs.iter().zip(&got) {
                    let want = decode(q);
                    assert_eq!(want, g.tokens);
                    let mut plain_q = *q;
                    plain_q.drafts = false;
                    let plain = run(k, &[plain_q]);
                    assert_eq!(plain[0].tokens, g.tokens);
                    if !q.drafts {
                        continue;
                    }
                    // the head did as told: it drafted, and kept none, some or
                    // all of what it drafted
                    assert!(g.drafted > 0);
                    if k == Some(0) {
                        assert_eq!(g.accepted, 0);
                    } else if k == Some(EVERY) {
                        assert_eq!(g.accepted, g.drafted);
                    } else {
                        assert!(g.accepted > 0 && g.accepted < g.drafted);
                    }
                }
            }
        }
    }
}

/// Upstream: `rollback_test.zig:186  test "rollback: fully accepted lone keep
/// is opt-in and preserves main's default call count"`.
#[test]
fn fully_accepted_lone_keep_is_opt_in_and_preserves_mains_default_call_count() {
    // main keeps a window only when part of it was rejected or cut (max_new
    // ends the last one short)
    let mut partial = [0usize; 2];
    let q = Req {
        max_new: 24,
        ..Req::new(&P1)
    };
    for (i, enabled) in [false, true].into_iter().enumerate() {
        let mut rig = Rig::create(Some(EVERY), 0, false);
        rig.target.borrow_mut().keep_full_lone = enabled;
        let s = rig.open(0, &q);
        // SAFETY: boxed, unmoved stream alive until released.
        unsafe { rig.engine().add_stream(s) }.unwrap();
        rig.finish();
        expect_fresh(&q, s);
        let t = rig.target.borrow();
        partial[i] = t.keep_calls - t.full_keeps;
        if enabled {
            assert!(t.full_keeps > 0);
        } else {
            // off: never a whole fully accepted lone window, so every keep is
            // one main's rule makes
            assert_eq!(t.full_keeps, 0);
        }
    }
    // the opt-in adds whole-window keeps only: the partial keeps main makes
    // are the same calls
    assert_eq!(partial[0], partial[1]);
}

/// Steps of the uncancelled run of `reqs`, which bound where a cancel can
/// land (rollback_test.zig:209 stepsOf).
fn steps_of(accepts: Option<usize>, reqs: &[Req]) -> usize {
    let mut rig = Rig::create(accepts, 0, false);
    for (i, q) in reqs.iter().enumerate() {
        let ptr = rig.open(i, q);
        // SAFETY: boxed, unmoved streams alive until released.
        unsafe { rig.engine().add_stream(ptr) }.unwrap();
    }
    rig.finish()
}

/// Upstream: `rollback_test.zig:218  test "rollback: a stream cancelled between
/// any two rounds leaves its peer and the next request in its slot as fresh
/// runs"`.
#[test]
fn a_stream_cancelled_between_any_two_rounds_leaves_its_peer_and_the_next_request_in_its_slot_as_fresh_runs()
 {
    let victims = [
        Req::new(&P1),
        Req {
            sampling: Some(SAMPLED),
            ..Req::new(&P1)
        },
        Req {
            drafts: false,
            ..Req::new(&P1)
        },
    ];
    let peer = Req {
        sampling: Some(OTHER),
        max_new: 30,
        ..Req::new(&P2)
    };
    let next = Req {
        max_new: 24,
        sampling: Some(SAMPLED),
        ..Req::new(&P3)
    };
    let mut cuts: usize = 0;
    for k in [Some(0), Some(1), Some(EVERY), None] {
        for v in &victims {
            let steps = steps_of(k, &[*v, peer]);
            for cut in 0..=steps {
                let mut rig = Rig::create(k, 0, false);
                let a = rig.open(0, v);
                let b = rig.open(1, &peer);
                // SAFETY: boxed, unmoved streams alive until released.
                unsafe {
                    rig.engine().add_stream(a).unwrap();
                    rig.engine().add_stream(b).unwrap();
                }
                rig.expect_states();
                for _ in 0..cut {
                    // SAFETY: the slot's stream is live until released.
                    if !unsafe { &*a }.finished {
                        rig.step();
                    }
                }
                // SAFETY: as above.
                if unsafe { &*a }.finished {
                    expect_fresh(v, a);
                } else {
                    // SAFETY: as above.
                    let before = unsafe { &*a }.emitted().len();
                    // SAFETY: the engine adopted `a`; the host's cancel
                    // between rounds.
                    unsafe { rig.engine().discard(a) };
                    cuts += 1;
                    // SAFETY: as above.
                    let sa = unsafe { &*a };
                    assert!(
                        sa.finished
                            && sa.reason == Reason::Cancelled
                            && sa.emitted().len() == before
                    );
                }
                assert!(rig.target.borrow().lane_for_test(a).is_none());
                rig.expect_states();
                // the cancelled stream's memory, as a reused job's
                let c = rig.open(0, &next);
                // SAFETY: boxed, unmoved stream alive until released.
                unsafe { rig.engine().add_stream(c) }.unwrap();
                rig.expect_states();
                rig.finish();
                expect_fresh(&peer, b);
                expect_fresh(&next, c);
                assert_eq!(rig.target.borrow().lanes_count(), 0);
            }
        }
    }
    assert!(cuts > 100);
}

/// The victim's prompt pass (whole, or a chunk between the peer's rounds),
/// cancelled at its `at`-th ask; its asks (rollback_test.zig:254 cancelInPass).
fn cancel_in_pass(k: Option<usize>, stepped: bool, v: &Req, at: usize) -> (usize, bool) {
    let chunks = 3;
    let peer = Req {
        sampling: Some(OTHER),
        max_new: 30,
        ..Req::new(&P2)
    };
    let next = Req {
        max_new: 24,
        sampling: Some(SAMPLED),
        ..Req::new(&P3)
    };
    let mut rig = Rig::create(k, chunks, stepped);
    let b = rig.open(1, &peer);
    // SAFETY: boxed, unmoved stream alive until released.
    unsafe { rig.engine().add_stream(b) }.unwrap();
    rig.step();
    let mut q = *v;
    q.cancel_at = Some(at);
    let a = rig.open(0, &q);
    let mut cancelled = false;
    if stepped {
        let mut first = true;
        rig.filling = Some(0);
        loop {
            // SAFETY: boxed, unmoved stream alive for the pass.
            let res = unsafe { rig.engine().fill_stream(a, first, 0) };
            match res {
                Ok(done) => {
                    first = false;
                    if done {
                        break;
                    }
                    if rig.engine().active_count() > 0 {
                        rig.step(); // the peer decodes between the victim's chunks
                    }
                }
                Err(err) => {
                    assert_eq!(err, Error::Cancelled);
                    cancelled = true;
                    break;
                }
            }
        }
        rig.filling = None;
    } else {
        // SAFETY: boxed, unmoved stream.
        match unsafe { rig.engine().add_stream(a) } {
            Ok(()) => {}
            Err(err) => {
                assert_eq!(err, Error::Cancelled);
                cancelled = true;
            }
        }
    }
    // SAFETY: the stream is alive in its slot.
    assert!(cancelled || !unsafe { &*a }.emitted().is_empty());
    if cancelled {
        assert!(rig.target.borrow().lane_for_test(a).is_none());
        // SAFETY: as above.
        assert_eq!(unsafe { &*a }.emitted().len(), 0);
    }
    rig.expect_states();
    if !cancelled {
        // SAFETY: as above; the host lifts the cancel before finishing.
        unsafe { (*a).cancel_check = None };
        rig.finish();
        expect_fresh(v, a);
    }
    let seen = rig.asks[0].as_ref().unwrap().get();
    let c = rig.open(0, &next);
    // SAFETY: boxed, unmoved stream alive until released.
    unsafe { rig.engine().add_stream(c) }.unwrap();
    rig.finish();
    expect_fresh(&peer, b);
    expect_fresh(&next, c);
    assert_eq!(rig.target.borrow().lanes_count(), 0);
    (seen, cancelled)
}

/// Upstream: `rollback_test.zig:281  test "rollback: a cancel at each ask of a
/// prompt pass, whole or between a peer's rounds, leaves the next request
/// fresh"`.
#[test]
fn a_cancel_at_each_ask_of_a_prompt_pass_whole_or_between_a_peers_rounds_leaves_the_next_request_fresh()
 {
    let victims = [
        Req::new(&P1),
        Req {
            sampling: Some(SAMPLED),
            ..Req::new(&P1)
        },
        Req {
            drafts: false,
            ..Req::new(&P1)
        },
    ];
    let mut cut: usize = 0;
    for k in [Some(0), None] {
        for stepped in [false, true] {
            for v in &victims {
                let whole = cancel_in_pass(k, stepped, v, usize::MAX);
                assert!(!whole.1 && whole.0 >= 3); // a chunk's ask each, then the open's
                for at in 1..=whole.0 {
                    let got = cancel_in_pass(k, stepped, v, at);
                    assert!(got.1);
                    cut += 1;
                }
            }
        }
    }
    assert!(cut >= 24);
}
