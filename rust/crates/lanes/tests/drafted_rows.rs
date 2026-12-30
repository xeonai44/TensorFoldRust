//! A wrapped target's logprob rows: offered only on request, and a drafted
//! stream's rows are the plain stream's.
//!
//! Port of `zig/src/core/lanes/drafted_rows_test.zig` (78 lines; 2 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Shared`, `base`). Labelled
//! adaptations: `target.backend().vtable.first_row != null` is
//! `Backend::has_first_row`; the wrapper is `Drafted` in an `Option` so the
//! engine borrows either it or the fake target; `s.rows` is a `Vec` of the
//! engine crate's `LogprobRow` (same fields as upstream `logprob.Row`).

mod harness;

use harness::{FakeDrafter, Shared, base};
use tensorfold_engine::Sampling;
use tensorfold_lanes::LogprobRow;
use tensorfold_lanes::backend::{Backend, FixedClock};
use tensorfold_lanes::config::Config;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const SAMPLED: Sampling = Sampling {
    seed: 5,
    temperature: 0.7,
    top_k: 0,
    top_p: 0.95,
    min_p: 0.0,
};

/// The stream's committed tokens and rows after `max_new` tokens, drafted (a
/// wrapper over the fake target) or plain (drafted_rows_test.zig:18 rowsOf).
fn rows_of(wrapped: bool, sampling: Option<Sampling>) -> (Vec<u32>, Vec<LogprobRow>, u64) {
    let mut target = Fake::new();
    let mut wrapped_target = if wrapped {
        let shared = Shared::new(FakeDrafter::default());
        let mut w = Drafted::init(Box::new(Fake::new()), Box::new(shared)).unwrap();
        w.first_rows = true;
        Some(w)
    } else {
        None
    };
    let cfg = {
        let m = match &wrapped_target {
            Some(w) => w.facts(base()),
            None => base(),
        };
        Config::new(&m, 16, 15).unwrap()
    };
    let mut clock = FixedClock::default();
    let backend: &mut dyn Backend = match &mut wrapped_target {
        Some(w) => w,
        None => &mut target,
    };
    let mut engine = Engine::init(&cfg, backend, &mut clock);
    let mut s = Box::new(Stream::init(Spec {
        id: "s",
        eos: &[96],
        sampling,
        drafts: wrapped,
        logprobs: Some(3),
        ..Spec::new("s", &P1, 40)
    }));
    // SAFETY: the boxed stream is live and unmoved until the engine releases it.
    unsafe { engine.add_stream(&mut *s) }.unwrap();
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    assert_eq!(s.emitted().len(), s.rows.len());
    (s.emitted().to_vec(), s.rows.clone(), s.drafted)
}

/// Upstream: `drafted_rows_test.zig:47  test "a wrapper offers the target's
/// first row only when asked"`.
#[test]
fn a_wrapper_offers_the_targets_first_row_only_when_asked() {
    let target = Fake::new();
    assert!(target.has_first_row());
    let shared = Shared::new(FakeDrafter::default());
    let mut w = Drafted::init(Box::new(Fake::new()), Box::new(shared)).unwrap();
    assert!(!w.has_first_row());
    w.first_rows = true;
    assert!(w.has_first_row());
}

/// Upstream: `drafted_rows_test.zig:60  test "drafted rounds give the rows of
/// one-token rounds, greedy and sampled"`.
#[test]
fn drafted_rounds_give_the_rows_of_one_token_rounds_greedy_and_sampled() {
    for sampling in [None, Some(SAMPLED)] {
        let (plain_tokens, plain_rows, _) = rows_of(false, sampling);
        let (drafted_tokens, drafted_rows, drafted) = rows_of(true, sampling);
        assert!(drafted > 0);
        assert_eq!(plain_tokens, drafted_tokens);
        assert_eq!(plain_rows.len(), drafted_rows.len());
        for ((p, d), t) in plain_rows.iter().zip(&drafted_rows).zip(&plain_tokens) {
            assert_eq!(*t, d.token);
            assert_eq!(p.token, d.token);
            assert_eq!(p.logprob.to_bits(), d.logprob.to_bits());
            assert_eq!(&p.ids[..p.count as usize], &d.ids[..d.count as usize]);
            assert_eq!(
                &p.logprobs[..p.count as usize],
                &d.logprobs[..d.count as usize]
            );
        }
    }
}
