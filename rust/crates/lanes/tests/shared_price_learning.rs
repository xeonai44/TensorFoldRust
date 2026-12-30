//! Independent plain prices coexist with signed row learning and
//! width-reaching rounds.
//!
//! Port of `zig/src/core/lanes/shared_price_learning_test.zig` (86 lines; 3
//! walks at `:18`, `:41`, `:55`). All 3 walks are mirrored.
//!
//! Labelled adaptation: boxed streams for stable `windows::who`/`Plan`
//! pointers; `Rule::new` replaces the field literal; `allocate_drafts` and
//! `row_term` are the public Rust helpers.

mod pricing_support;

use tensorfold_lanes::Sampling;
use tensorfold_lanes::allocate::{Cost, HeadCost, allocate_drafts, extend_costs, row_term};
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::depth::{Constants, Rule};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::table::Table;
use tensorfold_lanes::windows::{self, Kind, Plan};

const PROMPT: [u32; 1] = [1];
const HEAD_TOKENS: [u32; 2] = [7, 8];

fn rule(table: &Table) -> Rule {
    Rule::new(
        Constants {
            learn_rows: true,
            ..Constants::default()
        },
        &[0.01],
        2,
        table as *const Table,
        table as *const Table,
        0.0,
        true,
        false,
        8,
    )
}

/// Upstream: `shared_price_learning_test.zig:18  test "shared combined prices:
/// a measured plain intercept and a falling row fit remain independent"`.
#[test]
fn a_measured_plain_intercept_and_a_falling_row_fit_remain_independent() {
    let table = extend_costs(
        &[Cost { width: 1, ms: 10.0 }, Cost { width: 8, ms: 80.0 }],
        8,
    );
    for sampled in [false, true] {
        let mut r = rule(&table);
        for rows in [2u64, 4, 6] {
            for _ in 0..8 {
                let residual = 4.0 - 8.0 * (rows as f64 - 2.0);
                r.observe_shared(
                    2,
                    rows,
                    table.get(rows as i64).unwrap() + residual,
                    sampled,
                    0.0,
                    rows == 2,
                    false,
                )
                .unwrap();
            }
        }
        let price = r.shared_price(2, sampled).unwrap();
        assert!((4.0 - price.plain).abs() <= 1e-9);
        assert!((4.0 - price.fixed).abs() <= 1e-9);
        assert!((-8.0 - price.row).abs() <= 1e-9);
        assert!(r.shared_price(3, sampled).is_none());
        assert!(r.shared_price(2, !sampled).is_none());
        let probs = [0.5, 0.25];
        let probs = [probs.as_slice(), probs.as_slice()];
        let counts = allocate_drafts(
            &[1, 1],
            &probs,
            &table,
            price.fixed,
            8,
            HeadCost {
                plain_ms: Some(price.plain),
                row_ms: price.row,
                ..HeadCost::default()
            },
        );
        assert_eq!(counts, [2, 2]);
    }
}

/// Upstream: `shared_price_learning_test.zig:41  test "shared combined prices:
/// negative row corrections stop at the streams plain width"`.
#[test]
fn negative_row_corrections_stop_at_the_streams_plain_width() {
    let table = extend_costs(
        &[Cost { width: 1, ms: 10.0 }, Cost { width: 8, ms: 80.0 }],
        8,
    );
    for rows in 2..9u64 {
        let paid = row_term(
            &table,
            true,
            HeadCost {
                row_ms: -25.0,
                ..HeadCost::default()
            },
            rows,
            2,
        );
        assert!(table.get(rows as i64).unwrap() + paid >= table.get(2).unwrap());
    }
    let paid = row_term(
        &table,
        true,
        HeadCost {
            row_ms: -25.0,
            ..HeadCost::default()
        },
        8,
        2,
    );
    assert!((-60.0 - paid).abs() <= 1e-9);
}

/// Upstream: `shared_price_learning_test.zig:55  test "shared combined prices:
/// all three paired allocators reach the width being measured"`.
#[test]
fn all_three_paired_allocators_reach_the_width_being_measured() {
    for sampled in [false, true] {
        let costs = [Cost { width: 1, ms: 10.0 }, Cost { width: 8, ms: 80.0 }];
        let cfg = Config::new(
            &Model {
                exact_width: 8,
                mtp: true,
                drafts: 2,
                draft_prior: &[0.01, 0.01],
                mtp_step_ms: 0.0,
                plain_guard: true,
                hidden_rows: true,
                learn_row_costs: true,
                window_costs: &costs,
                ..Model::default()
            },
            8,
            7,
        )
        .unwrap();
        let cfg: &'static Config = Box::leak(Box::new(cfg));
        let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let mut e = Engine::init(cfg, target, clock);
        for _ in 0..4 {
            e.rule
                .observe_shared(2, 2, 22.0, sampled, 0.0, true, false)
                .unwrap();
        }
        assert!(e.rule.shared_price(2, sampled).is_some());
        assert_eq!(e.rule.row_cost.least_rows(2, sampled), 4);
        let mut streams: Vec<Box<Stream<'static>>> = (0..2)
            .map(|_| {
                Box::new(Stream::init(Spec {
                    id: "priced",
                    prompt: &PROMPT,
                    sampling: sampled.then(|| Sampling {
                        seed: 73,
                        temperature: 0.7,
                        ..Sampling::default()
                    }),
                    ..Spec::new("priced", &PROMPT, 100)
                }))
            })
            .collect();
        let ptrs: Vec<*mut Stream<'static>> = streams
            .iter_mut()
            .map(|s| &mut **s as *mut Stream<'static>)
            .collect();
        let mut plans: Vec<Plan<'static>> = ptrs
            .iter()
            .map(|&p| {
                let mut plan = pricing_support::plan(p, 1, Kind::Head);
                plan.tokens = &HEAD_TOKENS;
                plan
            })
            .collect();
        windows::allocate(&mut e, &mut plans).unwrap();
        assert_eq!(2, plans[0].count() + plans[1].count());
        // Safety: both pointers are live, boxed streams; each Who reaches its own depth state.
        let who = [unsafe { windows::who(ptrs[0]) }, unsafe {
            windows::who(ptrs[1])
        }];
        let mut out = [0i64; 2];
        e.rule
            .budgets_for(&who, pricing_support::no_copy_probe(), sampled, &mut out, 2)
            .unwrap();
        assert_eq!(out, [1, 1]);
        shared_drafts::budgets(&mut e, &plans, &[0, 1], &mut out).unwrap();
        assert_eq!(out, [1, 1]);
    }
}
