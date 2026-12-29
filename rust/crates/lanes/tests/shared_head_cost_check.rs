//! Host grants with real family facts and controlled head, copy and forward
//! prices.
//!
//! Port of `zig/src/core/lanes/shared_head_cost_check.zig` (130 lines):
//! `attached`, `replay`, `check` and the inline walk at `:108`. Labelled
//! adaptations: upstream's `@memset(e.rule.rates(win.who(s)), ...)` writes the
//! stream's depth rates through the rule's mutable slice; Rust's
//! `Rule::rates` is read-only, so the walk seeds the fresh stream's public
//! `depth` state directly (the same prior-length state `rates` would build),
//! and the synthetic copy proposer shares its call counter with `Rc<Cell<_>>`
//! where upstream points at `Result.calls`.

mod harness;

use std::cell::Cell;
use std::rc::Rc;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::depth::{State, Who};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};

const PROMPT: [u32; 3] = [1, 2, 3];
const CODE: [u32; 15] = [
    112, 114, 105, 110, 116, 40, 105, 41, 10, 32, 32, 32, 32, 105, 43,
];

/// Upstream's `Copy` proposer: a fixed continuation with a priced verdict.
struct CopyProposer {
    calls: Rc<Cell<usize>>,
}

impl Proposer for CopyProposer {
    fn propose(&mut self, _context: &[u32], most: i64) -> Result<&[u32], tensorfold_lanes::Error> {
        self.calls.set(self.calls.get() + 1);
        let most = usize::try_from(most.max(0)).unwrap_or(0).min(CODE.len());
        Ok(&CODE[..most])
    }

    fn last_match(&self) -> i64 {
        32
    }

    fn priced(&self) -> bool {
        true
    }

    fn observe(&mut self, _proposed: i64, _accepted: i64) {}
}

#[derive(Clone, Copy, Default)]
struct Result_ {
    calls: usize,
    depths: [i64; 16],
    grants: [usize; 16],
}

/// Upstream's `attached`: the wrapper's facts over a fake target and a drafter
/// carrying `facts`.
///
/// # Panics
/// The wrapper's feature-preparation refusal.
fn attached<'a>(
    target: Model<'a>,
    facts: tensorfold_lanes::drafter::Facts<'static>,
) -> Model<'a> {
    let head = harness::Shared::new(harness::FakeDrafter::with_facts(facts));
    // Leak the wrapper so the returned model can borrow its facts for `'a`
    // (upstream keeps the wrapper on the stack and copies the model out).
    let wrapper = Box::leak(Box::new(
        Drafted::init(Box::new(Fake::new()), Box::new(head)).unwrap(),
    ));
    wrapper.facts(target)
}

/// The fresh stream's depth state seeded with every rate equal to `rate`.
/// This mirrors `rule.rates(who)` initializing `State::new(&prior, n)` then
/// `@memset` over the whole slice.
fn seed_rates(stream: &mut Stream<'_>, rate: f64, rule: &tensorfold_lanes::depth::Rule) {
    let n = rule.prior.len().min((rule.most_drafts as usize).max(1));
    stream.depth = Some(State {
        p: vec![rate; n],
        rounds: 0,
        plain: None,
        wait: None,
        ms: None,
        copy_ms: None,
        copy_rounds: 0,
        last: None,
        probe: None,
        copy_plain: None,
        copy_wait: None,
        copy_band: None,
    });
}

fn plan(
    stream: *mut Stream<'static>,
    kind: Kind,
    held: u32,
    tokens: &'static [u32],
) -> Plan<'static> {
    Plan {
        stream,
        position: 0,
        kind,
        held,
        cost_probe_rows: None,
        probe_rows: None,
        tokens,
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }
}

/// Upstream's `replay`: build `n` streams, price their budgets through either
/// the shared or the legacy rule, then allocate their windows.
///
/// # Panics
/// Any engine, config or allocation refusal.
fn replay(model: Model<'_>, shared: bool, stale: bool) -> Result_ {
    let mut m = model;
    let n = 16usize
        .min(m.max_streams as usize)
        .min((m.batch_rows / 2) as usize);
    assert!(n >= 2);
    let rows = n + 8usize.min((m.batch_rows as usize).saturating_sub(n));
    let costs: Vec<Cost> = (1..=m.batch_rows)
        .map(|row| Cost {
            width: row,
            ms: if row as usize <= rows {
                5.0 + 0.2 * f64::from(row)
            } else {
                1000.0
            },
        })
        .collect();
    m.window_costs = &costs;
    m.shared_costs = &costs;
    let mut cfg = Config::new(&m, m.exact_width, m.drafts).unwrap();
    cfg.timed = false;
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = false;
    let calls = Rc::new(Cell::new(0usize));
    let mut streams: Vec<Box<Stream<'static>>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut s = Box::new(Stream::init(Spec {
            id: "code",
            prompt: &PROMPT,
            max_new: 128,
            ..Spec::new("code", &PROMPT, 128)
        }));
        let rate = if i == 0 {
            if stale {
                0.983
            } else {
                0.99
            }
        } else {
            0.01
        };
        seed_rates(&mut s, rate, &e.rule);
        if stale && i == 0 {
            let mut chance = 1.0;
            for _ in 0..cfg.most_drafts {
                chance *= 0.98;
                s.draft_chances.push(chance);
            }
        }
        if i == 1 {
            s.proposer = Some(Box::new(CopyProposer {
                calls: Rc::clone(&calls),
            }));
        }
        streams.push(s);
    }
    let mut current: Vec<Plan<'static>> = Vec::with_capacity(n);
    let mut whos: Vec<Who> = Vec::with_capacity(n);
    let mut heads: Vec<usize> = Vec::with_capacity(n);
    for (i, stream) in streams.iter_mut().enumerate() {
        let ptr: *mut Stream<'static> = &mut **stream as *mut Stream<'static>;
        // Safety: each stream is boxed, live and unmoved for the walk.
        whos.push(unsafe { windows::who(ptr) });
        heads.push(i);
        current.push(plan(ptr, Kind::None, 0, &[]));
    }
    let mut got = Result_::default();
    if shared {
        shared_drafts::budgets(&mut e, &current, &heads, &mut got.depths[..n]).unwrap();
    } else {
        let probe = windows::probe(&mut e);
        e.rule
            .budgets(&whos, probe, false, &mut got.depths[..n])
            .unwrap();
    }
    for i in 0..n {
        let depth = got.depths[i];
        current[i].kind = if i == 1 {
            Kind::Copy
        } else if depth > 0 {
            Kind::Head
        } else {
            Kind::None
        };
        current[i].held = if i == 1 { 0 } else { depth as u32 };
        current[i].tokens = if i == 1 { &CODE } else { &[] };
    }
    windows::allocate(&mut e, &mut current).unwrap();
    for i in 0..n {
        got.grants[i] = current[i].count();
    }
    got.calls = calls.get();
    got
}

/// Upstream's `check`: the real family's policy must opt in; the shared path
/// keeps copy grants and depth, and an uncapped control loses head grants.
///
/// # Panics
/// Any assertion, engine or allocation failure.
pub fn check(model: Model<'_>) {
    assert!(model.allocate_shared_drafts);
    assert!(!model.draft_probabilities && model.draft_confidence.is_none());
    for ms in [2.0, 0.0] {
        for stale in [false, true] {
            let mut m = model;
            m.mtp_step_ms = ms;
            let old = replay(m, false, stale);
            let next = replay(m, true, stale);
            assert!(old.calls <= 1);
            assert_eq!(1, next.calls);
            let hot: usize = if ms == 0.0 {
                (7u32.min(m.drafts)) as usize
            } else {
                usize::from(!m.plain_guard)
            };
            assert_eq!(hot, old.grants[0]);
            assert_eq!(8 - hot, old.grants[1]);
            assert_eq!(old.grants, next.grants);
            for (was, now) in old.depths.iter().zip(next.depths.iter()) {
                assert!(now <= was);
            }
            if ms > 0.0 {
                let mut uncapped = m;
                uncapped.limit_shared_drafts = false;
                let lost = replay(uncapped, true, false);
                assert!(lost.grants[0] > old.grants[0]);
                assert!(lost.grants[1] < old.grants[1]);
            }
        }
    }
}

/// Upstream: `shared_head_cost_check.zig:108  test "shared head costs:
/// attached node prices and confidence floors retain their existing rule"`.
#[test]
fn attached_node_prices_and_confidence_floors_retain_their_existing_rule() {
    let head = harness::Shared::new(harness::FakeDrafter::default());
    // The vtable-tweak walk adds a `chances` entry that always returns false.
    head.inner().borrow_mut().set_chances_entry(true);
    let wrapper =
        Drafted::init(Box::new(Fake::new()), Box::new(head.clone())).unwrap();
    let target = Model {
        exact_width: 16,
        limit_shared_drafts: true,
        ..Model::default()
    };
    assert!(wrapper.facts(target).limit_shared_drafts);
    head.inner().borrow_mut().facts_mut().tree_nodes = 8;
    assert!(!wrapper.facts(target).limit_shared_drafts);
    head.inner().borrow_mut().facts_mut().tree_nodes = 0;
    let confidence = Model {
        draft_confidence: Some(0.4),
        ..target
    };
    assert!(!wrapper.facts(confidence).limit_shared_drafts);
    let facts = head.inner().borrow().facts_static();
    let attached_facts = attached(
        Model {
            exact_width: 16,
            ..Model::default()
        },
        facts,
    );
    assert!(!attached_facts.limit_shared_drafts);
}

/// Port-added: the exported `check` gate over attached batched facts (the
/// family backends' call shape; upstream runs it from family tests rather
/// than this file).
#[test]
fn attached_batched_facts_pass_the_shared_head_cost_check() {
    for guard in [false, true] {
        for batched in [false, true] {
            let facts = tensorfold_lanes::drafter::Facts {
                depth: 6,
                step_ms: 2.0,
                plain_guard: guard,
                batched,
                ..tensorfold_lanes::drafter::Facts::default()
            };
            let target = Model {
                exact_width: 16,
                batch_rows: 32,
                max_streams: 16,
                limit_shared_drafts: true,
                ..Model::default()
            };
            let m = attached(target, facts);
            assert!(m.allocate_shared_drafts);
            check(m);
        }
    }
}
