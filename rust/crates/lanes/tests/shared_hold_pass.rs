//! A drafter's timed hold pass under a legacy cap (`limit_shared_drafts`):
//! the rule keeps its holds while they pay.
//!
//! Port of `zig/src/core/lanes/shared_hold_pass_test.zig` (61 lines; 4 walks
//! at `:46`, `:50`, `:54`, `:58`). All 4 walks are mirrored.
//!
//! Labelled adaptation: boxed streams and `Config::new` (which now carries
//! `Model.hold_costs` into `Constants.hold_costs`, matching `config.zig:214`).

mod pricing_support;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::hold_price::HoldCost;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{Kind, Plan};

const PROMPT: [u32; 1] = [1];
const COSTS: [Cost; 2] = [
    Cost { width: 1, ms: 12.0 },
    Cost {
        width: 32,
        ms: 44.0,
    },
];

/// Four drafting streams, three drafts each at 0.8 a depth; `holds` the
/// drafter's pass. Each stream's reserved depth. Upstream: `:13`.
fn round(holds: &[HoldCost]) -> [i64; 4] {
    round_absorbing(holds, 0.0)
}

/// `round`, a lazy drafter's absorb pass of `absorb_ms` paid by a round that
/// holds drafts. Upstream: `:18`.
fn round_absorbing(holds: &[HoldCost], absorb_ms: f64) -> [i64; 4] {
    // forward 12 ms a row plus about 1 ms a row more; plain 4 rows ~15 ms, 16 drafted rows ~27.5 ms, fixed 8 ms
    let model = Model {
        exact_width: 32,
        mtp: true,
        drafts: 3,
        draft_prior: &[0.8],
        plain_guard: true,
        hidden_rows: true,
        allocate_shared_drafts: true,
        limit_shared_drafts: true,
        hold_costs: holds,
        absorb_ms,
        window_costs: &COSTS,
        ..Model::default()
    };
    let cfg = Config::new(&model, 32, 3).unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    let mut streams: Vec<Box<Stream<'static>>> = (0..4)
        .map(|_| {
            Box::new(Stream::init(Spec {
                id: "pass",
                prompt: &PROMPT,
                ..Spec::new("pass", &PROMPT, 64)
            }))
        })
        .collect();
    let plans: Vec<Plan<'static>> = streams
        .iter_mut()
        .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::None))
        .collect();
    let mut out = [0i64; 4];
    shared_drafts::budgets(&mut e, &plans, &[0, 1, 2, 3], &mut out).unwrap();
    out
}

// Break-even: 4 tokens / 23.1 ms plain vs 11.8 / (35.5 ms + pass); the pass may cost up to ~32.7 ms at 4 streams.
const CHEAP: [HoldCost; 4] = [
    HoldCost {
        streams: 1,
        depth: 1,
        ms: 0.5,
    },
    HoldCost {
        streams: 1,
        depth: 3,
        ms: 1.0,
    },
    HoldCost {
        streams: 4,
        depth: 1,
        ms: 1.0,
    },
    HoldCost {
        streams: 4,
        depth: 3,
        ms: 2.0,
    },
];
const DEAR: [HoldCost; 4] = [
    HoldCost {
        streams: 1,
        depth: 1,
        ms: 20.0,
    },
    HoldCost {
        streams: 1,
        depth: 3,
        ms: 30.0,
    },
    HoldCost {
        streams: 4,
        depth: 1,
        ms: 40.0,
    },
    HoldCost {
        streams: 4,
        depth: 3,
        ms: 60.0,
    },
];

/// Upstream: `shared_hold_pass_test.zig:46`.
#[test]
fn a_pass_cheaper_than_the_drafts_it_buys_keeps_every_streams_drafter_depth() {
    assert_eq!(round(&CHEAP), [3, 3, 3, 3]);
}

/// Upstream: `shared_hold_pass_test.zig:50`.
#[test]
fn a_pass_dearer_than_the_drafts_it_buys_falls_back_to_copies() {
    assert_eq!(round(&DEAR), [0, 0, 0, 0]);
}

/// Upstream: `shared_hold_pass_test.zig:54`.
#[test]
fn no_timed_pass_leaves_the_legacy_cap_as_it_was() {
    assert_eq!(round(&[]), [3, 3, 3, 3]);
}

/// Upstream: `shared_hold_pass_test.zig:58`.
#[test]
fn a_lazy_drafters_absorb_pass_joins_the_cheap_passs_price() {
    assert_eq!(round_absorbing(&CHEAP, 1.0), [3, 3, 3, 3]);
    assert_eq!(round_absorbing(&CHEAP, 35.0), [0, 0, 0, 0]);
}
