//! A stream count's first plain trial pays one-off costs: the plain price
//! comes from later trials alone.
//!
//! Port of `zig/src/core/lanes/shared_warmup_test.zig` (168 lines; 2 walks at
//! `:146`, `:159`). Both walks are mirrored.
//!
//! Labelled adaptations: `HookedFake` receives `verify_after` and `draft_hook`
//! closures in place of the fake's copied vtable; the `Target` aggregate lives
//! in `Rc<RefCell<TargetState>>` so the verify hook, draft hook and clock share
//! it; `due(4, sampled)` drops the Zig allocator argument; boxed streams and a
//! leaked `Config` keep engine borrows stable.

mod pricing_support;

use std::cell::RefCell;
use std::rc::Rc;

use pricing_support::HookedFake;
use tensorfold_lanes::Sampling;
use tensorfold_lanes::backend::{Backend, Clock, Mark};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::shared_price::STALE;
use tensorfold_lanes::stream::{Spec, Stream};

const PLAIN_MS: f64 = 20.0; // a warm all-plain round of four streams
const WARMUP_MS: f64 = 4.0; // what the first all-plain round of four streams pays once
const FORWARD_MS: f64 = 17.0; // the load-time table's four-row forward
const LATER_FROM: u64 = 200; // four-stream rounds from which every round costs `Case.later` more
const SETTLED_FROM: u64 = 129; // the second trial's round and the one after it, which holds no drafts
const PROMPT: [u32; 3] = [1, 2, 3];

#[derive(Clone, Copy)]
struct Case {
    accept: f64,
    row_ms: f64,
    table_row_ms: f64,
    later: f64,
    max_new: u32,
}

struct TargetState {
    case: Case,
    cold: bool,
    ms: f64,
    windows: usize,
    fours: u64,
    credit: f64,
    last_rows: usize,
}

struct WarmClock {
    state: Rc<RefCell<TargetState>>,
}

impl Clock for WarmClock {
    fn start(&mut self) {}

    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        self.state.borrow().ms
    }
}

struct Run {
    tokens: Vec<Vec<u32>>,
    trials: [u64; 8],
    count: usize,
    rounds_after: usize,
    drafted_after: usize,
}

/// Four streams on a fake target priced by `case`; with `drafts`, each
/// trial's plain price is checked as it lands. Upstream: `shared_warmup_test.zig:87`.
fn run(case: Case, sampled: bool, drafts: bool) -> Run {
    let costs = [
        Cost { width: 1, ms: 10.0 },
        Cost {
            width: 4,
            ms: FORWARD_MS,
        },
        Cost {
            width: 8,
            ms: FORWARD_MS + 4.0 * case.table_row_ms,
        },
    ];
    // a slow estimate keeps each stream's acceptance near the target's own share
    let cfg = Config::new(
        &Model {
            exact_width: 8,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 1,
            draft_prior: &[case.accept],
            depth_rate: 0.02,
            copy_drafts: false,
            plain_guard: true,
            hidden_rows: true,
            window_costs: &costs,
            ..Model::default()
        },
        8,
        7,
    )
    .unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let state = Rc::new(RefCell::new(TargetState {
        case,
        cold: true,
        ms: 0.0,
        windows: 0,
        fours: 0,
        credit: 0.0,
        last_rows: 0,
    }));
    let mut target = HookedFake::new();
    let verify_state = Rc::clone(&state);
    target.verify_after = Some(Box::new(move |windows, last_rows| {
        let mut h = verify_state.borrow_mut();
        h.windows = windows.len();
        h.fours += u64::from(windows.len() == 4);
        h.last_rows = last_rows;
        let extra = (last_rows - windows.len()) as f64;
        h.ms = PLAIN_MS * windows.len() as f64 / 4.0 + h.case.row_ms * extra;
        if h.fours >= LATER_FROM {
            h.ms += h.case.later;
        }
        // the streams' first round switches their prompts to decoding; the
        // one-off cost lands on the next plain one
        if extra == 0.0
            && windows.len() == 4
            && h.cold
            && unsafe { (*windows[0].stream).rounds } > 0
        {
            h.ms += WARMUP_MS;
            h.cold = false;
        }
    }));
    let draft_state = Rc::clone(&state);
    target.draft_hook = Some(Box::new(move |inner, requests| {
        for r in requests {
            let kept = {
                let mut h = draft_state.borrow_mut();
                if r.depth > 0 {
                    h.credit += h.case.accept;
                }
                let kept = h.credit >= 1.0;
                if kept {
                    h.credit -= 1.0;
                }
                kept
            };
            let mut f = inner.borrow_mut();
            f.head_accepts = Some(usize::from(kept));
            f.draft(std::slice::from_ref(r))?;
        }
        Ok(())
    }));
    let clock: &'static mut WarmClock = Box::leak(Box::new(WarmClock {
        state: Rc::clone(&state),
    }));
    let target: &'static mut HookedFake = Box::leak(Box::new(target));
    let mut e = Engine::init(cfg, target, clock);
    let mut streams: Vec<Box<Stream<'static>>> = (0..4)
        .map(|_| {
            Box::new(Stream::init(Spec {
                id: "warm",
                prompt: &PROMPT,
                eos: &[],
                drafts,
                sampling: sampled.then(|| Sampling {
                    seed: 23,
                    temperature: 0.7,
                    ..Sampling::default()
                }),
                ..Spec::new("warm", &PROMPT, case.max_new)
            }))
        })
        .collect();
    for s in &mut streams {
        // Safety: boxed streams live and stay unmoved for the run.
        unsafe { e.add_stream(&mut **s) }.unwrap();
    }
    let mut out = Run {
        tokens: Vec::new(),
        trials: [0; 8],
        count: 0,
        rounds_after: 0,
        drafted_after: 0,
    };
    while e.active_count() > 0 {
        let four = e.active_count() == 4;
        let due = drafts && four && e.rule.shared_price.due(4, sampled);
        e.step().unwrap();
        let (windows, fours, rows) = {
            let h = state.borrow();
            (h.windows, h.fours, h.last_rows)
        };
        if !drafts || !four || windows != 4 {
            continue;
        }
        // a trial's streams hold no drafts, so the round after it verifies none
        let settled =
            fours > SETTLED_FROM && (out.count == 0 || fours != out.trials[out.count - 1] + 1);
        if due && rows == 4 {
            assert!(out.count < out.trials.len());
            out.trials[out.count] = fours;
            out.count += 1;
            let price = e.rule.shared_price(4, sampled);
            // the first trial is a warm-up: until the next one, the existing allocator stays in charge
            if out.count == 1 {
                assert!(price.is_none());
            } else {
                let later = if fours >= LATER_FROM { case.later } else { 0.0 };
                assert!((PLAIN_MS + later - FORWARD_MS - price.unwrap().plain).abs() <= 1e-9);
            }
        } else if settled {
            out.rounds_after += 1;
            out.drafted_after += usize::from(rows > 4);
        }
    }
    out.tokens = streams.iter().map(|s| s.emitted().to_vec()).collect();
    out
}

fn exact(case: Case, sampled: bool) -> Run {
    let oracle = run(case, sampled, false);
    let got = run(case, sampled, true);
    for (want, have) in oracle.tokens.iter().zip(got.tokens.iter()) {
        assert_eq!(want, have);
    }
    got
}

/// Upstream: `shared_warmup_test.zig:146  test "shared prices: a slow first
/// plain trial is dropped, so near-even drafts give way to plain rounds"`.
#[test]
fn a_slow_first_plain_trial_is_dropped_so_near_even_drafts_give_way_to_plain_rounds() {
    // an 8-row round costs 1.63x a warm plain one: one draft a stream pays above 0.63 acceptance, not at 0.6
    let case = Case {
        accept: 0.6,
        row_ms: 0.63 * PLAIN_MS / 4.0,
        table_row_ms: 2.25,
        later: 0.0,
        max_new: 700,
    };
    for sampled in [false, true] {
        let got = exact(case, sampled);
        assert!(got.rounds_after > 200);
        // plain rounds win; drafting is re-probed at most once a `stale` window, when the drafted point goes stale
        assert!(got.drafted_after <= got.rounds_after / STALE as usize + 1);
        assert_eq!(&got.trials[..got.count], &[64, 128]);
    }
}

/// Upstream: `shared_warmup_test.zig:159  test "shared prices: profitable
/// drafts keep winning, and each later trial replaces the plain price"`.
#[test]
fn profitable_drafts_keep_winning_and_each_later_trial_replaces_the_plain_price() {
    let case = Case {
        accept: 0.9,
        row_ms: 0.5,
        table_row_ms: 0.25,
        later: 1.0,
        max_new: 1400,
    };
    for sampled in [false, true] {
        let got = exact(case, sampled);
        // a missing price retries `every` rounds on, a measured one only once it is `stale`
        assert_eq!(&got.trials[..got.count], &[64, 128, 384, 640]);
        assert_eq!(got.rounds_after, got.drafted_after);
    }
}
