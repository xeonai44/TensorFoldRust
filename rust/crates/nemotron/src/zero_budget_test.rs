//! Nemotron Metal adapter facts on the host: counted shared head budgets and
//! copy grants with no device allocations.
//!
//! Port of `zig/src/families/nemotron/zero_budget_test.zig` (123 lines; walks
//! at `:101` and `:109`). The Metal adapter's facts are read through the host
//! [`facts_from`] helper over a `Costs` table and `Options`, the labelled
//! stand-in for upstream's `var b: Metal = undefined` field writes.
//!
//! Labelled adaptations: `Rule::rates` is read-only in Rust, so the walk seeds
//! each fresh stream's public `depth::State` (as the lanes integration
//! `shared_head_cost_check` walk does); the synthetic copy proposer shares its
//! call count through `Rc<Cell<_>>`; the long-skip gate
//! (`lanes.shared_draft_check.check`) lives in the lanes integration suite
//! (`lanes/tests/shared_draft_check.rs`), so the first walk pins the facts that
//! gate opts in on and the gate itself stays there.

use std::cell::Cell;
use std::rc::Rc;

use tensorfold_lanes::Sampling;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::depth::{Rule, State, Who};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};

use crate::backend::{Options, facts_from};
use crate::config::DRAFT_PRIOR;
use crate::timing::Costs;

const PROMPT: [u32; 3] = [1, 2, 3];
const CODE: [u32; 15] = [
    112, 114, 105, 110, 116, 40, 105, 41, 10, 32, 32, 32, 32, 105, 43,
];

/// Upstream's `Copy` proposer (`zero_budget_test.zig:8`): a fixed
/// continuation with a priced verdict.
struct CopyProposer {
    calls: Rc<Cell<usize>>,
}

impl Proposer for CopyProposer {
    fn propose(
        &mut self,
        _context: &[u32],
        max_draft: i64,
    ) -> Result<&[u32], tensorfold_lanes::Error> {
        self.calls.set(self.calls.get() + 1);
        let most = usize::try_from(max_draft.max(0))
            .unwrap_or(0)
            .min(CODE.len());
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

/// The fresh stream's depth state seeded with every rate equal to `rate`
/// (upstream `@memset(e.rule.rates(win.who(s)), ...)`).
fn seed_rates(stream: &mut Stream<'_>, rate: f64, rule: &Rule) {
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

fn plan(stream: *mut Stream<'static>) -> Plan<'static> {
    Plan {
        stream,
        position: 0,
        kind: Kind::None,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &[],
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

/// Upstream: `zero_budget_test.zig:22  fn replay`. Build `n` streams, price
/// their budgets through the shared or legacy rule, then allocate windows.
///
/// # Panics
/// Any engine, config or allocation refusal.
fn replay(model: Model<'_>, shared: bool, stale: bool, sampled: bool) -> Result_ {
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
        let sampling = sampled.then_some(Sampling {
            seed: 1234,
            temperature: 1.0,
            ..Sampling::default()
        });
        let mut s = Box::new(Stream::init(Spec {
            sampling,
            ..Spec::new("code", &PROMPT, 128)
        }));
        let rate = if i == 0 {
            if stale { 0.983 } else { 0.99 }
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
        current.push(plan(ptr));
    }
    let mut got = Result_::default();
    if shared {
        shared_drafts::budgets(&mut e, &current, &heads, &mut got.depths[..n]).unwrap();
    } else {
        let probe = windows::probe(&mut e);
        e.rule
            .budgets(&whos, probe, sampled, &mut got.depths[..n])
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

/// Upstream: `zero_budget_test.zig:69  fn check`.
///
/// # Panics
/// Any failed assertion.
fn check(model: Model<'_>) {
    assert!(model.allocate_shared_drafts);
    assert!(!model.draft_probabilities && model.draft_confidence.is_none());
    for ms in [4.0, 0.0] {
        for stale in [false, true] {
            for sampled in [false, true] {
                let mut m = model;
                m.mtp_step_ms = ms;
                let old = replay(m, false, stale, sampled);
                let next = replay(m, true, stale, sampled);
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
                    let lost = replay(uncapped, true, stale, sampled);
                    assert!(lost.grants[0] > old.grants[0]);
                    assert!(lost.grants[1] < old.grants[1]);
                }
            }
        }
    }
}

/// Mirrors `zero_budget_test.zig:101  test "zero grant: Nemotron Metal
/// preserves later drafts through a long shared skip"`: the Metal facts opt
/// in to shared draft allocation and the long-skip gate's model fields. The
/// counted long-skip gate itself is the lanes integration test
/// `shared_draft_check::check`; upstream's call is `check(b.facts(), false)`.
#[test]
fn zero_grant_nemotron_metal_preserves_later_drafts_through_a_long_shared_skip() {
    let costs = Costs::default();
    let options = Options {
        capacity: 512,
        streams: 16,
        ..Options::default()
    };
    let facts = facts_from(true, &costs, &options);
    assert!(facts.mtp && facts.speculate && facts.head_trees);
    assert!(facts.allocate_shared_drafts);
    assert!(facts.limit_shared_drafts);
    assert_eq!(facts.exact_width, 16);
    assert_eq!(facts.drafts, 4);
    assert_eq!(facts.draft_prior, DRAFT_PRIOR.as_slice());
    assert!(facts.gpu_tokens && facts.hidden_rows && facts.plain_share);
    assert_eq!(facts.batch_rows, 32);
    assert_eq!(facts.max_streams, 16);
    assert!(!facts.draft_probabilities && facts.draft_confidence.is_none());
    check(facts);
}

/// Mirrors `zero_budget_test.zig:109  test "shared head costs: Nemotron Metal
/// retains measured head prices and costed copy grants"`.
#[test]
fn shared_head_costs_nemotron_metal_retains_measured_head_prices_and_costed_copy_grants() {
    let costs = Costs {
        head_ms: 0.375,
        ..Costs::default()
    };
    for streams in [4usize, 8, 16] {
        let options = Options {
            capacity: 512,
            streams,
            ..Options::default()
        };
        let facts = facts_from(true, &costs, &options);
        assert_eq!(0.375, facts.mtp_step_ms);
        assert_eq!(streams as u32, facts.max_streams);
        check(facts);
    }
    let options = Options {
        capacity: 512,
        streams: 16,
        ..Options::default()
    };
    let plain = facts_from(false, &costs, &options);
    assert!(!plain.mtp && !plain.allocate_shared_drafts && !plain.limit_shared_drafts);
    assert_eq!(1, plain.exact_width);
    assert!(!plain.mtp && !plain.speculate && !plain.head_trees);
    assert!(plain.plain_share);
}
