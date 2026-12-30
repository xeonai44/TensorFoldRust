//! Block passes, chained heads and copied rows retain their distinct costs
//! through calibration.
//!
//! Port of `zig/src/core/lanes/shared_price_modes_test.zig` (159 lines; 5
//! walks at `:56`, `:72`, `:109`, `:130`, `:146`). All 5 walks are mirrored.
//!
//! Labelled adaptations: boxed streams and leaked `Config`/`Fake`/`FixedClock`
//! (Engine borrows them); upstream mutates `cfg.mtp_step_ms`/`draft_step_ms`
//! after `Engine.init`, which Rust's shared `&Config` forbids, so the two
//! later-budget cases of the mixed-copy walk rebuild the same setup with the
//! modified config (the first `budgets` call leaves the rule and streams
//! untouched); the stateful `Copier` becomes a `Proposer` impl; `FakeDrafter`
//! and the wrapper come from `tests/harness` (`Shared` keeps the handle after
//! `Drafted::init`); `Prices::block_price` is the public block price.

mod harness;
mod pricing_support;

use harness::{FakeDrafter, Shared};
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::shared_price::{self, Prices, STALE};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};
use tensorfold_lanes::{Error, Sampling};

const PROMPT: [u32; 3] = [1, 2, 3];
const ONE: [u32; 1] = [1];
const COSTS: [Cost; 2] = [
    Cost { width: 1, ms: 10.0 },
    Cost {
        width: 64,
        ms: 10.0,
    },
];
const CHANCES: [f64; 4] = [0.4, 0.04, 0.004, 0.0004];
const COPY_TOKENS: [u32; 4] = [7, 7, 7, 7];
const CODE: [u32; 4] = [7, 7, 7, 7];

/// Upstream: `shared_price_modes_test.zig:14  fn mtp`.
fn mtp(n: usize, sampled: bool, limited: bool, old_depth: u32) {
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            mtp: true,
            speculate: true,
            drafts: 4,
            draft_prior: &[0.4, 0.1, 0.1, 0.1],
            mtp_step_ms: 2.0,
            draft_step_ms: 1.0,
            draft_streams: true,
            copy_drafts: false,
            allocate_shared_drafts: true,
            limit_shared_drafts: limited,
            plain_guard: true,
            hidden_rows: true,
            batch_rows: 64,
            window_costs: &COSTS,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    let mut streams: Vec<Box<Stream<'static>>> = (0..n)
        .map(|_| {
            Box::new(Stream::init(Spec {
                id: "mtp",
                prompt: &PROMPT,
                sampling: sampled.then(|| Sampling {
                    seed: 19,
                    temperature: 1.0,
                    ..Sampling::default()
                }),
                ..Spec::new("mtp", &PROMPT, 1000)
            }))
        })
        .collect();
    for s in &mut streams {
        s.rounds = 1;
        s.draft_chances.extend_from_slice(&CHANCES);
    }
    let plans: Vec<Plan<'static>> = streams
        .iter_mut()
        .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::None))
        .collect();
    let heads: Vec<usize> = (0..n).collect();
    let mut budgets = [0i64; 8];
    for round in 1..129usize {
        let trial = shared_price::calibrate(&mut e, &plans);
        assert_eq!(round == 64 || round == 128, trial);
        let head = f64::from(old_depth) * 2.0 + f64::from(old_depth - 1);
        e.rule
            .observe_shared(
                n as u32,
                if trial {
                    n as u64
                } else {
                    (n * (old_depth as usize + 1)) as u64
                },
                if trial { 12.0 } else { 12.0 + head },
                sampled,
                if trial { 0.0 } else { head },
                trial,
                trial,
            )
            .unwrap();
        if round == 63 || round == 64 || round == 128 {
            shared_drafts::budgets(&mut e, &plans[..n], &heads[..n], &mut budgets[..n]).unwrap();
            let want: i64 = if round < 128 && !limited { 4 } else { 1 };
            for &got in &budgets[..n] {
                assert_eq!(
                    want, got,
                    "mtp n={n} sampled={sampled} limited={limited} old_depth={old_depth} round={round}"
                );
            }
        }
    }
    for _ in 0..16 {
        e.rule
            .observe_shared(n as u32, n as u64, 12.0, sampled, 0.0, true, false)
            .unwrap();
    }
    shared_drafts::budgets(&mut e, &plans[..n], &heads[..n], &mut budgets[..n]).unwrap();
    for &got in &budgets[..n] {
        assert_eq!(1, got);
    }
    assert!(e.rule.shared_price(1, sampled).is_none());
}

/// Upstream: `shared_price_modes_test.zig:56  test "shared price modes: MTP at
/// two four eight streams pays steps before and after calibration"`.
#[test]
fn mtp_at_two_four_eight_streams_pays_steps_before_and_after_calibration() {
    for n in [2usize, 4, 8] {
        for sampled in [false, true] {
            for limited in [false, true] {
                for old_depth in [1u32, 3] {
                    mtp(n, sampled, limited, old_depth);
                }
            }
        }
    }
}

struct Copier;

impl Proposer for Copier {
    fn propose(&mut self, _context: &[u32], _max_draft: i64) -> Result<&[u32], Error> {
        Ok(&CODE)
    }

    fn last_match(&self) -> i64 {
        100
    }

    fn priced(&self) -> bool {
        true
    }

    fn observe(&mut self, _proposed: i64, _accepted: i64) {}
}

struct Mixed {
    e: Engine<'static>,
    _streams: Vec<Box<Stream<'static>>>,
    plans: Vec<Plan<'static>>,
}

/// The mixed-copy setup: `copy_mode` selects the original copy stream
/// (proposer, drafting) or the modified one (no proposer, plain) from the
/// later `!block` cases. Upstream mutates the same streams/config after the
/// first budgets call; Rust rebuilds the unchanged state around the new
/// config values.
fn mixed_setup(block: bool, mtp_step_ms: f64, draft_step_ms: f64, copy_mode: bool) -> Mixed {
    let mut cfg = Config::new(
        &Model {
            fixed_draft_block: block,
            exact_width: 16,
            mtp: true,
            drafts: 4,
            draft_streams: true,
            mtp_step_ms,
            draft_step_ms,
            plain_guard: true,
            hidden_rows: true,
            batch_rows: 64,
            allocate_shared_drafts: true,
            window_costs: &COSTS,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    cfg.copy_rate = 1.0;
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    e.alone = false;
    e.rule
        .observe_shared(2, 2, 12.0, false, 0.0, true, false)
        .unwrap();
    e.rule
        .observe_shared(2, 4, 16.0, false, 4.0, false, false)
        .unwrap();
    let mut streams: Vec<Box<Stream<'static>>> = Vec::new();
    if copy_mode {
        streams.push(Box::new(Stream::init(Spec {
            id: "copy",
            prompt: &PROMPT,
            proposer: Some(Box::new(Copier)),
            ..Spec::new("copy", &PROMPT, 100)
        })));
        streams.push(Box::new(Stream::init(Spec {
            id: "head",
            prompt: &PROMPT,
            ..Spec::new("head", &PROMPT, 100)
        })));
        streams[1]
            .draft_chances
            .extend_from_slice(&[0.9, 0.01, 0.001, 0.0001]);
    } else {
        streams.push(Box::new(Stream::init(Spec {
            id: "copy",
            prompt: &PROMPT,
            drafts: false,
            ..Spec::new("copy", &PROMPT, 100)
        })));
        streams.push(Box::new(Stream::init(Spec {
            id: "head",
            prompt: &PROMPT,
            ..Spec::new("head", &PROMPT, 100)
        })));
        streams[1]
            .draft_chances
            .extend_from_slice(&[0.8, 0.7, 0.01, 0.001]);
    }
    let plans: Vec<Plan<'static>> = streams
        .iter_mut()
        .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::None))
        .collect();
    Mixed {
        e,
        _streams: streams,
        plans,
    }
}

/// Upstream: `shared_price_modes_test.zig:72  test "shared price modes: mixed
/// copied rows never pay a neural step or start a block pass"`.
#[test]
fn mixed_copied_rows_never_pay_a_neural_step_or_start_a_block_pass() {
    for block in [false, true] {
        let mut first = mixed_setup(block, 4.0, 0.0, true);
        let mut budgets = [0i64; 1];
        shared_drafts::budgets(&mut first.e, &first.plans, &[1], &mut budgets).unwrap();
        assert_eq!(0, budgets[0]);
        if !block {
            for (extra, want) in [(0.0, 2i64), (10.0, 1i64)] {
                let mut later = mixed_setup(false, 1.0, extra, false);
                shared_drafts::budgets(&mut later.e, &later.plans, &[1], &mut budgets).unwrap();
                assert_eq!(want, budgets[0]);
            }
        }
    }
}

/// Upstream: `shared_price_modes_test.zig:109  test "shared price modes:
/// copy-only shared windows retain the measured row feedback"`.
#[test]
fn copy_only_shared_windows_retain_the_measured_row_feedback() {
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            plain_guard: true,
            hidden_rows: true,
            batch_rows: 64,
            window_costs: &COSTS,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    e.rule
        .observe_shared(2, 2, 12.0, false, 0.0, true, false)
        .unwrap();
    e.rule
        .observe_shared(2, 10, 52.0, false, 0.0, false, false)
        .unwrap();
    assert!((5.0 - e.rule.shared_price(2, false).unwrap().row).abs() <= 1e-9);
    let mut streams: Vec<Box<Stream<'static>>> = vec![
        Box::new(Stream::init(Spec {
            id: "copy-a",
            prompt: &ONE,
            ..Spec::new("copy-a", &ONE, 100)
        })),
        Box::new(Stream::init(Spec {
            id: "copy-b",
            prompt: &ONE,
            ..Spec::new("copy-b", &ONE, 100)
        })),
    ];
    let mut plans: Vec<Plan<'static>> = streams
        .iter_mut()
        .map(|s| {
            let mut plan = pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::Copy);
            plan.tokens = &COPY_TOKENS;
            plan
        })
        .collect();
    windows::allocate(&mut e, &mut plans).unwrap();
    assert_eq!(2, plans[0].count());
    assert_eq!(2, plans[1].count());
}

/// Upstream: `shared_price_modes_test.zig:130  test "shared price modes: the
/// wrapper carries a drafter's explicit fixed-block fact"`.
#[test]
fn the_wrapper_carries_a_drafters_explicit_fixed_block_fact() {
    let head = Shared::new(FakeDrafter::default());
    let wrapped = Drafted::init(Box::new(Fake::new()), Box::new(head.clone())).unwrap();
    assert!(
        !wrapped
            .facts(Model {
                exact_width: 16,
                ..Model::default()
            })
            .fixed_draft_block
    );
    head.inner().borrow_mut().facts_mut().fixed_block = true;
    let m = wrapped.facts(Model {
        exact_width: 16,
        ..Model::default()
    });
    assert!(m.fixed_draft_block);
    let cfg = Config::new(&m, 16, 15).unwrap();
    assert!(cfg.k.fixed_draft_block);
}

/// Upstream: `shared_price_modes_test.zig:146  test "shared price modes: a
/// stale expensive block can be measured again without retaining the spike"`.
#[test]
fn a_stale_expensive_block_can_be_measured_again_without_retaining_the_spike() {
    let mut p = Prices::new();
    p.observe_head(4, 4, 2.0, 0.0, false, true, false);
    p.observe_head(4, 8, 200.0, 4.0, false, false, false);
    for _ in 0..STALE - 1 {
        p.observe_head(4, 4, 2.0, 0.0, false, true, false);
    }
    assert_eq!(200.0, p.block_price(4, false, 2.0, 0.0, 0.0).unwrap().fixed);
    p.observe_head(4, 4, 2.0, 0.0, false, true, false);
    assert!(p.block_price(4, false, 2.0, 0.0, 0.0).is_none());
    p.observe_head(4, 8, 10.0, 2.0, false, false, false);
    assert_eq!(10.0, p.block_price(4, false, 2.0, 0.0, 0.0).unwrap().fixed);
    assert_eq!(2.0, p.block_price(4, false, 2.0, 0.0, 0.0).unwrap().head);
}
