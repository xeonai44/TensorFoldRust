//! Shared depth exploration through the real grant, window trim and depth
//! observation, with synthetic prices.
//!
//! Port of `zig/src/core/lanes/depth_probe_test.zig` (170 lines; 3 walks at
//! `:110`, `:126`, `:136`). All 3 walks are mirrored.
//!
//! Labelled adaptations: `e.arena.reset` is not public and no temporary here
//! reaches the arena; stream arrays are boxed `Vec`s so `windows::who`/`Plan`
//! pointers stay stable; `expectEqualDeep(old, next)` becomes a derived
//! `PartialEq` on `Replay`; upstream's `noCopy` callback is
//! `pricing_support::no_copy`.

mod pricing_support;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::depth::{Constants, Rule, State, Who};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::table::Table;
use tensorfold_lanes::windows::{self, Kind, Plan};

const PRIOR: [f64; 8] = [0.8, 0.72, 0.68, 0.62, 0.58, 0.55, 0.5, 0.5];

#[derive(Clone, Debug, PartialEq)]
struct Replay {
    deepest: u32,
    crossed: [u32; 8],
    last: [u32; 8],
    trimmed: u32,
    untried_stays_prior: bool,
}

impl Default for Replay {
    fn default() -> Replay {
        Replay {
            deepest: 0,
            crossed: [0; 8],
            last: [0; 8],
            trimmed: 0,
            untried_stays_prior: true,
        }
    }
}

// These complete linear fixtures reproduce a prior-limited grant; they are not
// measured device tables.
/// Upstream: `depth_probe_test.zig:27  fn replay`.
fn replay(n: usize, intercept: f64, slope: f64, head_ms: f64, enabled: bool) -> Replay {
    let costs: Vec<Cost> = (1..=32)
        .map(|row| Cost {
            width: row,
            ms: intercept + slope * f64::from(row),
        })
        .collect();
    let cfg = Config::new(
        &Model {
            exact_width: 32,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 8,
            draft_prior: &PRIOR,
            window_costs: &costs,
            mtp_step_ms: head_ms,
            hidden_rows: true,
            ..Model::default()
        },
        32,
        31,
    )
    .unwrap();
    let forward = cfg.shared_costs.get(n as i64).unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    if !enabled {
        e.rule.k.depth_probe_every = 0;
    }
    e.rule
        .observe_overhead(n as u32, n as u64, forward, false, 0.0)
        .unwrap();
    let mut streams: Vec<Box<Stream<'static>>> = (0..n)
        .map(|_| {
            Box::new(Stream::init(Spec {
                id: "replay",
                prompt: &[1],
                eos: &[],
                ..Spec::new("replay", &[1], 100_000)
            }))
        })
        .collect();
    let ptrs: Vec<*mut Stream<'static>> = streams
        .iter_mut()
        .map(|s| &mut **s as *mut Stream<'static>)
        .collect();
    let mut got = Replay::default();
    let mut produced = [0u32; 8];
    for round in 1..129u32 {
        // Safety: each pointer is a live, boxed stream for the whole loop.
        let whos: Vec<Who> = ptrs.iter().map(|&p| unsafe { windows::who(p) }).collect();
        let mut offered = [0i64; 8];
        e.rule
            .budgets(
                &whos[..n],
                pricing_support::no_copy_probe(),
                false,
                &mut offered[..n],
            )
            .unwrap();
        let mut plans: Vec<Plan<'static>> = ptrs[..n]
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let mut plan = pricing_support::plan(p, 0, Kind::Head);
                plan.held = offered[i] as u32;
                plan
            })
            .collect();
        windows::allocate(&mut e, &mut plans).unwrap();
        let mut rows: usize = n;
        for (i, plan) in plans.iter().enumerate() {
            let kept: u32 = plan.count() as u32;
            assert!(kept <= offered[i] as u32);
            got.trimmed += u32::from(kept < offered[i] as u32);
            got.deepest = got.deepest.max(kept);
            got.last[i] = kept;
            produced[i] += 1 + kept;
            if got.crossed[i] == 0 && produced[i] >= 400 {
                got.crossed[i] = round;
            }
            e.rule
                .observe_depth(whos[i], kept as i64, kept as i64)
                .unwrap();
            rows += kept as usize;
        }
        assert!(rows <= 32);
    }
    if got.deepest < PRIOR.len() as u32 {
        for s in &streams {
            got.untried_stays_prior = got.untried_stays_prior
                && s.depth.as_ref().unwrap().p[got.deepest as usize] == PRIOR[got.deepest as usize];
        }
    }
    got
}

#[derive(Clone, Copy)]
struct Seen {
    deepest: u32,
    crossed: &'static [u32],
    last: &'static [u32],
    trimmed: u32,
}

fn expect_seen(want: Seen, got: &Replay) {
    assert_eq!(want.deepest, got.deepest);
    assert_eq!(want.crossed, &got.crossed[..want.crossed.len()]);
    assert_eq!(want.last, &got.last[..want.last.len()]);
    assert_eq!(want.trimmed, got.trimmed);
}

const REPLAYS: [[[Seen; 2]; 2]; 2] = [
    [
        [
            Seen {
                deepest: 6,
                crossed: &[62, 62],
                last: &[6, 6],
                trimmed: 0,
            },
            Seen {
                deepest: 8,
                crossed: &[59, 57],
                last: &[7, 8],
                trimmed: 11,
            },
        ],
        [
            Seen {
                deepest: 4,
                crossed: &[83, 83, 83, 83],
                last: &[4, 4, 4, 4],
                trimmed: 0,
            },
            Seen {
                deepest: 5,
                crossed: &[75, 83, 83, 76],
                last: &[5, 5, 5, 5],
                trimmed: 9,
            },
        ],
    ],
    [
        [
            Seen {
                deepest: 6,
                crossed: &[61, 61],
                last: &[6, 6],
                trimmed: 0,
            },
            Seen {
                deepest: 8,
                crossed: &[54, 56],
                last: &[8, 8],
                trimmed: 2,
            },
        ],
        [
            Seen {
                deepest: 4,
                crossed: &[82, 82, 82, 82],
                last: &[4, 4, 4, 4],
                trimmed: 0,
            },
            Seen {
                deepest: 6,
                crossed: &[75, 71, 72, 74],
                last: &[5, 6, 5, 5],
                trimmed: 9,
            },
        ],
    ],
];

/// Upstream: `depth_probe_test.zig:110  test "shared depth probe: grants learn
/// past a prior cap through ordinary window pricing"`.
#[test]
fn grants_learn_past_a_prior_cap_through_ordinary_window_pricing() {
    for (price_idx, price) in [(50.0, 3.0), (55.0, 2.8)].into_iter().enumerate() {
        for (n_idx, n) in [2usize, 4].into_iter().enumerate() {
            let want = &REPLAYS[price_idx][n_idx];
            let old = replay(n, price.0, price.1, 1.0, false);
            let next = replay(n, price.0, price.1, 1.0, true);
            expect_seen(want[0], &old);
            expect_seen(want[1], &next);
            assert_eq!(if n == 2 { 6 } else { 4 }, old.deepest);
            assert!(old.untried_stays_prior);
            assert!(next.deepest > old.deepest);
            assert!(next.trimmed > 0);
            for &round in &next.crossed[..n] {
                assert!(round > 0 && round <= 128);
            }
        }
    }
}

/// Upstream: `depth_probe_test.zig:126  test "shared depth probe: eight
/// streams already filling 32 rows stay unchanged"`.
#[test]
fn eight_streams_already_filling_32_rows_stay_unchanged() {
    let old = replay(8, 100.0, 0.0, 0.0, false);
    let next = replay(8, 100.0, 0.0, 0.0, true);
    assert_eq!(old, next);
    assert_eq!(3, next.deepest);
    expect_seen(
        Seen {
            deepest: 3,
            crossed: &[100; 8],
            last: &[3; 8],
            trimmed: 0,
        },
        &next,
    );
}

/// Upstream: `depth_probe_test.zig:136  test "shared depth probe: every
/// eighth grant adds at most one row and rotates streams"`.
#[test]
fn every_eighth_grant_adds_at_most_one_row_and_rotates_streams() {
    let empty = Table::new();
    let mut r = Rule::new(
        Constants::default(),
        &PRIOR,
        8,
        &empty,
        &empty,
        0.0,
        false,
        false,
        32,
    );
    let mut costs = Table::new();
    for row in 1..33 {
        costs.put(row, 50.0 + 3.0 * row as f64);
    }
    r.shared_costs = &costs as *const Table;
    let mut states: [Option<State>; 4] = std::array::from_fn(|_| None);
    let base = states.as_mut_ptr();
    let whos: [Who; 4] = std::array::from_fn(|i| Who {
        // Safety: each entry reaches its own disjoint state.
        state: unsafe { base.add(i) },
        sampled: false,
        draft_room: 100,
        finished: false,
        forced: false,
        granted: None,
        gain: None,
        grant_short: false,
        lone: false,
        stream: None,
    });
    let probe = pricing_support::no_copy_probe();
    r.k.depth_probe_every = 0;
    let mut before = [0i64; 4];
    r.budgets(&whos, probe, false, &mut before).unwrap();
    r.k.depth_probe_every = 8;
    r.shared_rounds = 0;
    let mut seen = [false; 4];
    for round in 1..33usize {
        let mut after = [0i64; 4];
        r.budgets(&whos, probe, false, &mut after).unwrap();
        let mut extras: i64 = 0;
        for i in 0..4 {
            assert!(after[i] == before[i] || after[i] == before[i] + 1);
            extras += after[i] - before[i];
            if after[i] > before[i] {
                seen[i] = true;
            }
        }
        assert_eq!(i64::from(round % 8 == 0), extras);
    }
    assert!(seen.iter().all(|&s| s));
}
