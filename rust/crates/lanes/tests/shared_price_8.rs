//! Eight-stream calibration regression with a deterministic host cost record.
//!
//! Port of `zig/src/core/lanes/shared_price_8_test.zig` (81 lines; 1 walk at
//! `:39`). The walk is mirrored.
//!
//! Labelled adaptations: upstream copies the fake's vtable to override the
//! optional `probabilities` slot; `pricing_support::HookedFake` supplies that
//! slot over a shared `Fake`. Boxed streams and leaked config/clock keep the
//! pointers stable while the engine borrows them.

mod pricing_support;

use tensorfold_lanes::Sampling;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::shared_price;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};

const COSTS: [Cost; 7] = [
    Cost { width: 1, ms: 38.0 },
    Cost { width: 8, ms: 40.0 },
    Cost {
        width: 16,
        ms: 42.0,
    },
    Cost {
        width: 32,
        ms: 48.0,
    },
    Cost {
        width: 64,
        ms: 65.0,
    },
    Cost {
        width: 68,
        ms: 67.0,
    },
    Cost {
        width: 128,
        ms: 120.0,
    },
];
const CHANCES: [f64; 15] = [
    0.9, 0.75, 0.6, 0.48, 0.39, 0.32, 0.26, 0.24, 0.17, 0.14, 0.115, 0.095, 0.08, 0.06, 0.04,
];
const HEADS: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
const TOKENS: [u32; 15] = [7; 15];
const WANT: [i64; 8] = [8, 8, 8, 8, 7, 7, 7, 7]; // 60 drafts over eight streams: 7.5 each
const PROMPT: [u32; 3] = [1, 2, 3];

/// Upstream: `shared_price_8_test.zig:30  fn check`.
fn check(e: &mut Engine<'_>, plans: &mut [Plan<'static>]) {
    let mut budgets = [0i64; 8];
    shared_drafts::budgets(e, plans, &HEADS, &mut budgets).unwrap();
    assert_eq!(WANT, budgets);
    for plan in plans.iter_mut() {
        *plan = pricing_support::plan(plan.stream, 1, Kind::Head);
        plan.tokens = &TOKENS;
    }
    windows::allocate(e, plans).unwrap();
    for (plan, want) in plans.iter().zip(WANT.iter()) {
        assert_eq!(want, &(plan.count() as i64));
    }
}

/// Upstream: `shared_price_8_test.zig:39  test "shared combined prices: eight
/// streams keep 7.5 drafts across calibration of a fixed block cost"`.
#[test]
fn eight_streams_keep_7_5_drafts_across_calibration_of_a_fixed_block_cost() {
    for sampled in [false, true] {
        let cfg = Config::new(
            &Model {
                fixed_draft_block: true,
                exact_width: 64,
                mtp: true,
                drafts: 15,
                draft_probabilities: true,
                allocate_shared_drafts: true,
                draft_streams: true,
                mtp_step_ms: 1.0,
                copy_drafts: false,
                plain_guard: true,
                hidden_rows: true,
                batch_rows: 128,
                window_costs: &COSTS,
                ..Model::default()
            },
            64,
            63,
        )
        .unwrap();
        let cfg: &'static Config = Box::leak(Box::new(cfg));
        let mut target = pricing_support::HookedFake::new();
        target.probabilities = Some(Box::new(|_s, out| {
            assert!(out.len() <= CHANCES.len());
            out.copy_from_slice(&CHANCES[..out.len()]);
            Ok(true)
        }));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let mut e = Engine::init(cfg, &mut target, clock);
        let mut streams: Vec<Box<Stream<'static>>> = (0..8)
            .map(|_| {
                Box::new(Stream::init(Spec {
                    id: "eight",
                    prompt: &PROMPT,
                    sampling: sampled.then(|| Sampling {
                        seed: 19,
                        temperature: 1.0,
                        ..Sampling::default()
                    }),
                    ..Spec::new("eight", &PROMPT, 1000)
                }))
            })
            .collect();
        for s in &mut streams {
            s.rounds = 1;
            s.draft_chances.extend_from_slice(&CHANCES);
        }
        let mut plans: Vec<Plan<'static>> = streams
            .iter_mut()
            .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::None))
            .collect();
        for round in 1..129usize {
            let trial = shared_price::calibrate(&mut e, &plans);
            assert_eq!(round == 64 || round == 128, trial);
            // Recorded host costs: 67 forward + 40 fixed draft work; plain is 40 forward + 2 overhead.
            e.rule
                .observe_shared(
                    8,
                    if trial { 8 } else { 68 },
                    if trial { 42.0 } else { 107.0 },
                    sampled,
                    if trial { 0.0 } else { 8.0 },
                    trial,
                    trial,
                )
                .unwrap();
            if round == 63 || round == 64 {
                assert!(e.rule.shared_price(8, sampled).is_none());
                check(&mut e, &mut plans);
            }
        }
        check(&mut e, &mut plans);
        let p = e.rule.shared_price(8, sampled).unwrap();
        assert!((2.0 - p.plain).abs() <= 1e-9);
        assert!((0.0 - p.row).abs() <= 1e-9);
        // More plain observations cannot make the positive drafted options forget the block's fixed work.
        for _ in 0..32 {
            e.rule
                .observe_shared(8, 8, 42.0, sampled, 0.0, true, false)
                .unwrap();
        }
        check(&mut e, &mut plans);
    }
}
