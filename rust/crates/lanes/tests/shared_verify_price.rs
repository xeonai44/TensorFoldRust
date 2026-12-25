//! Width selection spends rows on drafts already held; producing the next
//! drafts is priced separately.
//!
//! Port of `zig/src/core/lanes/shared_verify_price_test.zig` (42 lines).

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};

/// The two streams' planned counts for a shared round with `step_ms` a head
/// step, `observed_head` measured, `residual` past the forward and `chance`
/// acceptance (shared_verify_price_test.zig:8).
fn held(step_ms: f64, observed_head: f64, residual: f64, chance: f64) -> [usize; 2] {
    let cfg = Config::new(
        &Model {
            exact_width: 4,
            mtp: true,
            drafts: 1,
            draft_prior: &[chance],
            mtp_step_ms: step_ms,
            plain_guard: true,
            hidden_rows: true,
            window_costs: &[Cost { width: 1, ms: 10.0 }, Cost { width: 4, ms: 10.0 }],
            ..Model::default()
        },
        4,
        3,
    )
    .unwrap();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.rule
        .observe_shared(2, 2, 12.0, false, 0.0, true, false)
        .unwrap();
    e.rule
        .observe_shared(
            2,
            4,
            12.0 + residual + observed_head,
            false,
            observed_head,
            false,
            false,
        )
        .unwrap();
    let mut streams: [Stream<'static>; 2] = [
        Stream::init(Spec::new("held", &[1], 64)),
        Stream::init(Spec::new("held", &[1], 64)),
    ];
    let mut plans: [Plan<'static>; 2] = [
        Plan {
            stream: &mut streams[0],
            position: 1,
            kind: Kind::Head,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens: &[7],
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
        },
        Plan {
            stream: &mut streams[1],
            position: 1,
            kind: Kind::Head,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens: &[7],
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
        },
    ];
    windows::allocate(&mut e, &mut plans).unwrap();
    [plans[0].count(), plans[1].count()]
}

/// Upstream: `shared_verify_price_test.zig:26  test "shared prices: verify
/// never pays another step for an existing draft"`.
#[test]
fn verify_never_pays_another_step_for_an_existing_draft() {
    assert_eq!(held(3.0, 0.0, 1.0, 0.5), [1, 1]);
    assert_eq!(held(300.0, 0.0, 1.0, 0.5), [1, 1]);
}

/// Upstream: `shared_verify_price_test.zig:31  test "shared prices: each
/// verify option retains the same measured head fixed cost"`.
#[test]
fn each_verify_option_retains_the_same_measured_head_fixed_cost() {
    assert_eq!(held(0.0, 0.0, 8.0, 0.4), [0, 0]);
    assert_eq!(held(0.0, 200.0, 8.0, 0.4), [1, 1]);
}
