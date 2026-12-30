//! The production wrapper distinguishes prompt ingestion from accepted live rows.
//!
//! Port of `zig/src/core/lanes/drafted_role_test.zig` (62 lines; 2 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Shared`, `Mode`, `run`, `base`).
//! Labelled adaptations: `Shared`/`Rc<RefCell<_>>` replaces the raw
//! `*FakeDrafter`; the committed callback is a local closure; the boxed stream
//! and engine borrow are scoped so the stream outlives the engine.

mod harness;

use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::{Backend, FixedClock};
use tensorfold_lanes::config::Config;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};

const P1: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

/// Upstream: `drafted_role_test.zig:18  test "an external drafter's rounds
/// commit the one-token decode, greedy and sampled, and its drafts land"`.
#[test]
fn an_external_drafters_rounds_commit_the_one_token_decode_greedy_and_sampled_and_its_drafts_land() {
    let sampled = Sampling {
        seed: 5,
        temperature: 0.7,
        top_p: 0.95,
        ..Sampling::default()
    };
    for s in [None, Some(sampled)] {
        let drafted = harness::run(
            &[harness::Case {
                prompt: P1,
                sampling: s,
                drafts: true,
                ..harness::Case::default()
            }],
            harness::Mode::Wrapped,
            false,
        );
        let plain = harness::run(
            &[harness::Case {
                prompt: P1,
                sampling: s,
                drafts: false,
                ..harness::Case::default()
            }],
            harness::Mode::Plain,
            false,
        );
        assert_eq!(plain.tokens[0], drafted.tokens[0]);
        // four in five of its drafts are the target's, so far more than chance (1 in 97) land
        assert!(drafted.drafted > 0 && drafted.accepted * 3 > drafted.drafted);
        let h = drafted.head.borrow();
        assert!(h.rows >= P1.len() as u64 - 1 + drafted.tokens[0].len() as u64 - 1);
        assert_eq!(P1.len() as u64, h.prompt_rows);
        assert!(h.live_rows > 0);
    }
}

/// Upstream: `drafted_role_test.zig:33  test "the drafter wrapper sees the
/// committed callback before its first hold"`.
#[test]
fn the_drafter_wrapper_sees_the_committed_callback_before_its_first_hold() {
    let mut seen = false;
    let mut head = harness::FakeDrafter::default();
    head.observe_first = Some(&mut seen as *mut bool);
    let shared = harness::Shared::new(head);
    let head = shared.inner();
    let mut target = Fake::new();
    target.first_before_draft = true;
    target.keep_full_lone = true;
    let mut wrapped = Drafted::init(Box::new(target), Box::new(shared)).unwrap();
    assert!(wrapped.first_before_draft());
    assert!(wrapped.keep_full_lone());
    let cfg = Config::new(&wrapped.facts(harness::base()), 16, 15).unwrap();
    let mut clock = FixedClock::default();
    let mut stream = Box::new(Stream::init(Spec::new("order", P1, 8)));
    let ptr = &mut *stream as *mut Stream<'_>;
    let mut engine = Engine::init(&cfg, &mut wrapped, &mut clock);
    let mut hook = || {
        seen = true;
    };
    // SAFETY: boxed, unmoved stream alive until after the engine drops.
    unsafe { engine.add_stream_committed(ptr, &mut hook) }.unwrap();
    assert!(seen && head.borrow().ordered && head.borrow().holds > 0);
    // SAFETY: the engine adopted the stream.
    unsafe { engine.discard(ptr) };
}
