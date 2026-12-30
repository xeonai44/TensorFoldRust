//! Streams join, end and cancel beside held drafts and reuse freed streams;
//! drafted == plain, token for token.
//!
//! Port of `zig/src/core/lanes/slot_reuse_test.zig` (172 lines; 1 walk).
//! Labelled adaptations: the fake target is shared through
//! `harness::SharedBackend` (`Rc<RefCell<Fake>>`) so its lanes/counters stay
//! readable between steps; the per-request `SuffixLookup`s are owned inside
//! each stream's `Spec.proposer` (no parallel lookup array); the prompt table
//! is leaked for the streams' `'static` borrows; `Fake::cache`/`digest` are
//! `lane_for_test` and core Wyhash seed `0x2138` over native-endian rows
//! (fake.zig:537-545); `e.late.request != null` is `Engine.late.has_request()`;
//! `handover.discard` is `handover::discard`.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use harness::SharedBackend;
use tensorfold_core::wyhash::Wyhash;
use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::handover;
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Reason, Spec, Stream};

/// A request: the step it may join, its length, and the steps after joining
/// that a cancel comes (None: none) (slot_reuse_test.zig:11 Request).
#[derive(Clone, Copy)]
struct Request {
    join: usize,
    max_new: u32,
    cancel: Option<usize>,
    sampled: bool,
}

impl Request {
    const fn sampled(join: usize, max_new: u32, cancel: Option<usize>) -> Request {
        Request {
            join,
            max_new,
            cancel,
            sampled: true,
        }
    }
    const fn cancel(join: usize, max_new: u32, cancel: usize) -> Request {
        Request {
            join,
            max_new,
            cancel: Some(cancel),
            sampled: false,
        }
    }
}

/// Arrivals, early ends and cancels across three slots; every request's
/// prompt is 12 tokens (fake's cycle needs one) (slot_reuse_test.zig:17).
const REQUESTS: [Request; 8] = [
    Request {
        join: 0,
        max_new: 30,
        cancel: None,
        sampled: false,
    },
    Request::sampled(0, 6, None),
    Request::cancel(0, 40, 4),
    Request {
        join: 2,
        max_new: 25,
        cancel: None,
        sampled: false,
    },
    Request::sampled(3, 12, None),
    Request::cancel(5, 35, 9),
    Request::sampled(6, 20, None),
    Request {
        join: 9,
        max_new: 18,
        cancel: None,
        sampled: false,
    },
];

/// The window shapes drafted rounds can verify, and the per-stream state a
/// reused slot must not inherit (slot_reuse_test.zig:29 Shape).
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    slots: usize,
    mtp: bool,
    shared: bool,
    pipelined: bool,
    tree: bool,
    repeat: bool,
    priced: bool,
    late: bool,
}

impl Default for Shape {
    fn default() -> Shape {
        Shape {
            name: "",
            slots: 3,
            mtp: true,
            shared: true,
            pipelined: true,
            tree: false,
            repeat: false,
            priced: false,
            late: false,
        }
    }
}

fn shape(name: &'static str, f: impl FnOnce(&mut Shape)) -> Shape {
    let mut s = Shape {
        name,
        ..Shape::default()
    };
    f(&mut s);
    s
}

fn shapes() -> [Shape; 7] {
    [
        shape("shared chains", |_| {}),
        shape("solo rounds", |s| s.shared = false),
        shape("copies", |s| {
            s.mtp = false;
            s.repeat = true;
        }),
        shape("not pipelined", |s| s.pipelined = false),
        shape("trees", |s| {
            s.tree = true;
            s.repeat = true;
        }),
        shape("priced", |s| s.priced = true),
        shape("late drafts", |s| {
            s.slots = 1;
            s.shared = false;
            s.late = true;
        }),
    ]
}

#[derive(Clone)]
struct Run {
    tokens: Vec<Vec<u32>>,
    reasons: Vec<Reason>,
    drafted: u64,
    branch_rows: u64,
    reuses: usize,
    pending_joins: usize,
    pending_cancels: usize,
}

impl Run {
    fn new() -> Run {
        Run {
            tokens: vec![Vec::new(); REQUESTS.len()],
            reasons: vec![Reason::None; REQUESTS.len()],
            drafted: 0,
            branch_rows: 0,
            reuses: 0,
            pending_joins: 0,
            pending_cancels: 0,
        }
    }
}

fn prompt(i: usize) -> [u32; 12] {
    std::array::from_fn(|j| ((i * 13 + j * 7 + 3) % 89) as u32)
}

fn digest(rows: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(rows.len() * 4);
    for row in rows {
        bytes.extend_from_slice(&row.to_ne_bytes());
    }
    Wyhash::hash(0x2138, &bytes)
}

fn pending(e: &Engine<'_>) -> bool {
    if e.late.has_request() {
        return true; // a lone stream's next draft, waiting for the host
    }
    e.live.iter().any(|&s| {
        // SAFETY: every live entry is a live boxed stream under the crate invariants.
        let x = unsafe { &*s };
        x.next.is_some() || x.inflight.is_some()
    })
}

/// `reqs` run on one engine as the schedule says; `only` runs one request
/// alone, uncancelled (the reference) (slot_reuse_test.zig:71 stress).
fn stress(sh: Shape, drafts: bool, only: Option<usize>) -> Run {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    let mut cfg = Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: sh.pipelined,
            mtp: sh.mtp,
            speculate: sh.mtp,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: sh.shared,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            lone_cost_tile: if sh.priced { 4 } else { 0 },
            copy_guard: sh.priced,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    if sh.tree {
        cfg.fill_lanes = 9;
    }
    let _ = sh.name;
    let target = Rc::new(RefCell::new(Fake::new()));
    {
        let mut t = target.borrow_mut();
        t.cycle_after = if sh.repeat { Some(0) } else { None };
        t.probe_prompt = 12;
        t.ranked = sh.tree;
        t.defer_lone_draft = sh.late;
    }
    // The engine borrows its config/backend/clock for 'static because the
    // slot table holds Stream<'static> (its prompts are leaked above). Each
    // stress run is short and bounded, so the three boxes are leaked here.
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let backend: &'static mut SharedBackend<Fake> =
        Box::leak(Box::new(SharedBackend(Rc::clone(&target))));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut engine = Engine::init(cfg, backend, clock);

    let prompts: &'static [[u32; 12]; REQUESTS.len()] =
        Box::leak(Box::new(std::array::from_fn(prompt)));
    let mut out = Run::new();
    let mut slots: [Option<Box<Stream<'static>>>; 3] = [None, None, None];
    let mut held: [Option<usize>; 3] = [None, None, None]; // the request each slot's stream serves
    let mut used: [bool; 3] = [false; 3];
    let mut joined: [usize; 3] = [0; 3]; // the step each slot's stream joined
    let mut next: usize = only.unwrap_or(0);
    let last = only.map_or(REQUESTS.len(), |i| i + 1);
    let mut step: usize = 0;
    while next < last || held[..sh.slots].iter().any(Option::is_some) {
        if step > 4000 {
            panic!("Stalled");
        }
        for i in 0..sh.slots {
            // a finished stream's job ends: the host frees it, its slot is free
            let Some(r) = held[i] else { continue };
            let ptr = {
                let b = slots[i].as_ref().unwrap();
                &**b as *const Stream<'static> as *mut Stream<'static>
            };
            let cancel = if only.is_none() {
                REQUESTS[r].cancel
            } else {
                None
            };
            // SAFETY: the slot's stream is live until released or discarded.
            if !unsafe { &*ptr }.finished && cancel.is_some_and(|c| step >= joined[i] + c) {
                out.pending_cancels += usize::from(pending(&engine));
                // SAFETY: the engine adopted this stream.
                unsafe { handover::discard(&mut engine, ptr) };
            }
            // SAFETY: as above.
            let s = unsafe { &*ptr };
            if !s.finished {
                continue;
            }
            out.tokens[r] = s.emitted().to_vec();
            out.reasons[r] = s.reason;
            out.drafted += s.drafted;
            out.branch_rows += s.branch_rows;
            slots[i] = None;
            held[i] = None;
        }
        while next < last && (only.is_some() || REQUESTS[next].join <= step) {
            let Some(i) = (0..sh.slots).find(|&i| held[i].is_none()) else {
                break;
            };
            out.pending_joins += usize::from(pending(&engine));
            out.reuses += usize::from(used[i]);
            used[i] = true;
            let lookup = SuffixLookup::new(Params {
                min_match: if sh.tree { 1000 } else { 4 },
                ..Params::default()
            })
            .unwrap();
            let q = REQUESTS[next];
            let mut spec = Spec::new("reuse", &prompts[next], q.max_new);
            spec.eos = &[96];
            spec.sampling = if q.sampled {
                Some(Sampling {
                    seed: 100 + next as u64,
                    ..Sampling::default()
                })
            } else {
                None
            };
            spec.drafts = drafts;
            spec.proposer = Some(Box::new(lookup));
            slots[i] = Some(Box::new(Stream::init(spec)));
            held[i] = Some(next);
            joined[i] = step;
            let ptr = {
                let b = slots[i].as_ref().unwrap();
                &**b as *const Stream<'static> as *mut Stream<'static>
            };
            // SAFETY: the boxed stream is live and unmoved until released.
            unsafe { engine.add_stream(ptr) }.unwrap();
            next += 1;
        }
        if engine.active_count() == 0 {
            step += 1;
            continue;
        }
        engine.step().unwrap();
        // the cache holds the committed context, never a rejected row
        {
            let t = target.borrow();
            for i in 0..sh.slots {
                if held[i].is_none() {
                    continue;
                }
                let ptr = {
                    let b = slots[i].as_ref().unwrap();
                    &**b as *const Stream<'static> as *mut Stream<'static>
                };
                let Some(rows) = t.lane_for_test(ptr).map(|v| v.history.to_vec()) else {
                    continue;
                };
                // SAFETY: the slot's stream is live until released.
                let fresh = &unsafe { &*ptr }.context;
                assert!(rows.len() == fresh.len() || rows.len() + 1 == fresh.len());
                assert_eq!(digest(&fresh[..rows.len()]), digest(&rows));
            }
        }
        step += 1;
    }
    out
}

/// Upstream: `slot_reuse_test.zig:143  test "slot reuse: drafted replies equal
/// each request's plain reply as streams join, end, cancel and reuse slots"`.
#[test]
fn drafted_replies_equal_each_requests_plain_reply_as_streams_join_end_cancel_and_reuse_slots() {
    for sh in shapes() {
        let drafted = stress(sh, true, None);
        let plain = stress(sh, false, None);
        for (i, q) in REQUESTS.iter().enumerate() {
            let alone = stress(sh, false, Some(i));
            let want = &alone.tokens[i];
            for got in [&drafted, &plain] {
                if q.cancel.is_some() && got.reasons[i] == Reason::Cancelled {
                    assert!(got.tokens[i].len() <= want.len());
                    assert_eq!(&want[..got.tokens[i].len()], got.tokens[i].as_slice());
                } else {
                    assert_eq!(want, &got.tokens[i]);
                    assert_eq!(alone.reasons[i], got.reasons[i]);
                }
            }
        }
        // the schedule did what it is for: reuses, joins and cancels beside
        // pending drafts, and drafted windows
        assert!(
            drafted.reuses >= 3 && drafted.drafted > 0,
            "{}: reuses {} drafted {}",
            sh.name,
            drafted.reuses,
            drafted.drafted
        );
        // copies are made in a round and never held across one, so only a
        // head can hold drafts at a cancel
        if sh.mtp {
            assert!(drafted.pending_cancels > 0, "{}: pending cancels", sh.name);
        }
        if sh.slots > 1 {
            assert!(drafted.pending_joins > 0, "{}: pending joins", sh.name);
        }
        if sh.tree {
            assert!(drafted.branch_rows > 0, "{}: branch rows", sh.name);
        }
    }
}
