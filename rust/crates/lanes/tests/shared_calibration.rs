//! Calibration spacing follows executed trials even where the exact forward
//! width has no price.
//!
//! Port of `zig/src/core/lanes/shared_calibration_test.zig` (57 lines; 2 walks
//! at `:50`, `:54`). Both walks are mirrored.
//!
//! Labelled adaptations: upstream clears and restores `cfg.shared_costs.slots[2]`
//! while the engine holds `&Config`; Rust's `Config` is immutably borrowed by
//! the engine, so the test clones the full table, clears slot 2 in the config
//! before `Engine::init`, and at `priced_from` repoints the public
//! `e.rule.shared_costs` at the clone (the only reader of the row's forward
//! price, while `calibrate` reads only `e.cfg.shared_costs.is_empty()`).
//! Streams are boxed; `calibrate` is infallible in Rust.

mod pricing_support;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::shared_price;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::table::Table;
use tensorfold_lanes::windows::{Kind, Plan};

const PROMPT: [u32; 1] = [1];

/// 192 rounds of two streams, the two-row forward priced from round
/// `priced_from` on (`None`: never). Upstream: `shared_calibration_test.zig:13`.
fn calibrations(priced_from: Option<usize>, want: &[usize], priced_at: Option<usize>) {
    let costs = [Cost { width: 1, ms: 10.0 }, Cost { width: 4, ms: 10.0 }];
    let mut cfg = Config::new(
        &Model {
            exact_width: 4,
            mtp: true,
            drafts: 1,
            plain_guard: true,
            hidden_rows: true,
            window_costs: &costs,
            ..Model::default()
        },
        4,
        3,
    )
    .unwrap();
    let full: Table = cfg.shared_costs.clone();
    assert!(cfg.shared_costs.clear_slot(2));
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    let mut streams: Vec<Box<Stream<'static>>> = (0..2)
        .map(|_| {
            Box::new(Stream::init(Spec {
                id: "calibration",
                prompt: &PROMPT,
                ..Spec::new("calibration", &PROMPT, 1000)
            }))
        })
        .collect();
    for s in &mut streams {
        s.rounds = 1;
    }
    let plans: Vec<Plan<'static>> = streams
        .iter_mut()
        .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::None))
        .collect();
    let mut trials: Vec<usize> = Vec::new();
    for round in 1..193usize {
        if priced_from == Some(round) {
            e.rule.shared_costs = &full as *const Table;
        }
        let due = shared_price::calibrate(&mut e, &plans);
        if due {
            trials.push(round);
            assert!(!shared_price::calibrate(&mut e, &plans));
        }
        // between trials, drafted work at plain width: it never moves the plain point
        e.rule
            .observe_shared(2, 2, 12.0, false, 0.0, due, due)
            .unwrap();
        assert_eq!(
            priced_at.is_some_and(|at| round >= at),
            e.rule.shared_price(2, false).is_some()
        );
    }
    assert_eq!(trials, want);
}

/// Upstream: `shared_calibration_test.zig:50  test "shared prices: a missing
/// forward width cannot repeat a calibration or stop its clock"`.
#[test]
fn a_missing_forward_width_cannot_repeat_a_calibration_or_stop_its_clock() {
    calibrations(None, &[64, 128, 192], None);
}

/// Upstream: `shared_calibration_test.zig:54  test "shared prices: a count's
/// first plain trial warms it up, measured or not, and the next one prices it"`.
#[test]
fn a_counts_first_plain_trial_warms_it_up_and_the_next_one_prices_it() {
    calibrations(Some(1), &[64, 128], Some(128));
    calibrations(Some(100), &[64, 128], Some(128));
}
