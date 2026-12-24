//! Decisions' label scores reach a lanes backend that gives them, on the
//! engine thread, and nowhere else.
//!
//! Port of `zig/src/core/lane_host_score_test.zig` (the exit walk needs the
//! unported engine-thread init hook and is skipped; the stress walk's held
//! futex schedule has no Rust equivalent, so an ordinary concurrent-asker
//! walk stands in for it).

use super::*;
use crate::backend::{DecideError as BackendDecideError, FixedClock};
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host_score::{self, Ask, AskKind};
use std::sync::{Arc, Mutex};
use tensorfold_engine::{DecideError, Decision, ScoreError};

#[allow(clippy::mut_from_ref)]
fn core_with(setup: impl FnOnce(&mut Fake)) -> crate::engine::Engine<'static> {
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(&Model::default(), 1, 0).expect("the test config"),
    ));
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    setup(fake);
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    crate::engine::Engine::init(cfg, fake, clock)
}

/// Upstream: `lane_host_score_test.zig:21  test "an engine whose backend gives
/// no score refuses decisions as unsupported"`.
#[test]
fn an_engine_whose_backend_gives_no_score_refuses_decisions_as_unsupported() {
    let host = LaneHost::new(core_with(|_| {}), Info { lanes: 1, ..Info::default() });
    let mut logits = [0.0f64; 2];
    assert_eq!(
        host.score(&[1, 2], &[3, 4], &mut logits, true),
        Err(ScoreError::Unsupported)
    );
}

/// Upstream: `lane_host_score_test.zig:35  test "a backend's score runs on the
/// engine thread, a failure comes back as Failed, and a stopped host fails"`.
#[test]
fn a_backends_score_runs_on_the_engine_thread_and_a_stopped_host_fails() {
    let thread = Arc::new(Mutex::new(None));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (t, c) = (thread.clone(), calls.clone());
    let host = LaneHost::new(
        core_with(move |fake| {
            fake.score_hook = Some(Box::new(move |prompt, labels, logits, mass| {
                *t.lock().unwrap() = Some(std::thread::current().id());
                c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if labels.is_empty() {
                    return Err(crate::Error::Backend("EmptyLabels".into()));
                }
                for (i, v) in logits.iter_mut().enumerate() {
                    *v = (prompt.len() + i) as f64;
                }
                Ok(if mass { 7.5 } else { 0.0 })
            }));
        }),
        Info { lanes: 1, ..Info::default() },
    )
    .start();
    let mut logits = [0.0f64; 3];
    let lse = host
        .score(&[1, 2, 3, 4], &[9, 8, 7], &mut logits, true)
        .expect("the score");
    assert_eq!(7.5, lse);
    assert_eq!(logits, [4.0, 5.0, 6.0]);
    assert!(thread.lock().unwrap().unwrap() != std::thread::current().id());
    assert_eq!(
        host.score(&[1], &[], &mut logits[..0], true),
        Err(ScoreError::Failed)
    );
    assert_eq!(2, calls.load(std::sync::atomic::Ordering::SeqCst));
    host.stop();
    assert_eq!(
        host.score(&[1], &[2], &mut logits[..1], false),
        Err(ScoreError::Failed)
    );
    assert_eq!(2, calls.load(std::sync::atomic::Ordering::SeqCst));
}

fn queued_ask(fields: impl FnOnce(&mut Ask)) -> Arc<Mutex<Ask>> {
    let mut ask = Ask {
        kind: AskKind::Score,
        prompt: vec![1],
        labels: vec![2],
        logits: vec![0.0],
        mass: false,
        branches: Vec::new(),
        counts: Vec::new(),
        logsumexp: 0.0,
        refused: false,
        problem: String::new(),
        failed: false,
        done: false,
    };
    fields(&mut ask);
    Arc::new(Mutex::new(ask))
}

/// Upstream: `lane_host_score_test.zig:83  test "a queue answered while the
/// host closes runs the started score and fails the rest"`.
#[test]
fn a_queue_answered_while_the_host_closes_runs_the_started_score_and_fails_the_rest() {
    let slot: Arc<Mutex<Option<Arc<LaneHost>>>> = Arc::new(Mutex::new(None));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (s, c) = (slot.clone(), calls.clone());
    let host = Arc::new(LaneHost::new(
        core_with(move |fake| {
            fake.score_hook = Some(Box::new(move |_prompt, _labels, logits, _mass| {
                c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let h = s.lock().unwrap().clone().expect("the host");
                lane_host_score::close(&h);
                for v in logits.iter_mut() {
                    *v = 1.0;
                }
                Ok(0.0)
            }));
        }),
        Info { lanes: 1, ..Info::default() },
    ));
    *slot.lock().unwrap() = Some(Arc::clone(&host));
    let asks = vec![
        queued_ask(|_| {}),
        queued_ask(|_| {}),
        queued_ask(|_| {}),
    ];
    for a in &asks {
        host.scores.lock().unwrap().asks.push(Arc::clone(a));
    }
    lane_host_score::answer(&host);
    assert_eq!(1, calls.load(std::sync::atomic::Ordering::SeqCst));
    {
        let a = asks[0].lock().unwrap();
        assert!(!a.failed && a.done);
        assert_eq!(a.logits, [1.0]);
    }
    for a in &asks[1..] {
        let a = a.lock().unwrap();
        assert!(a.failed && a.done);
    }
}

/// Upstream: `lane_host_score_test.zig:140  test "a backend with score and
/// decide gets Engine.decide; score alone keeps the per-question path"`.
#[test]
fn a_backend_with_score_and_decide_gets_the_packed_path() {
    let score_only = LaneHost::new(
        core_with(|fake| {
            fake.score_hook = Some(Box::new(|_, _, _, _| Ok(0.0)));
        }),
        Info { lanes: 1, ..Info::default() },
    );
    let mut logits = [0.0f64; 1];
    let mut d = Decision {
        trunk: &[1],
        branches: &[&[2]],
        counts: &[1],
        labels: &[3],
        logits: &mut logits,
        ..Decision::default()
    };
    assert_eq!(score_only.decide(&mut d), Err(DecideError::Unsupported));

    let both = LaneHost::new(
        core_with(|fake| {
            fake.score_hook = Some(Box::new(|_, _, _, _| Ok(0.0)));
            fake.decide_hook = Some(Box::new(|_, _, _, _, logits| {
                for (i, v) in logits.iter_mut().enumerate() {
                    *v = i as f64;
                }
                Ok(())
            }));
        }),
        Info { lanes: 1, ..Info::default() },
    )
    .start();
    assert_eq!(both.decide(&mut d), Ok(()));
    both.stop();

    // a backend that decides but gives no score gets neither hook
    let decide_only = LaneHost::new(
        core_with(|fake| {
            fake.decide_hook = Some(Box::new(|_, _, _, _, _| Ok(())));
        }),
        Info { lanes: 1, ..Info::default() },
    );
    let mut other_logits = [0.0f64; 1];
    assert_eq!(
        decide_only.score(&[1], &[2], &mut other_logits, false),
        Err(ScoreError::Unsupported)
    );
    assert_eq!(decide_only.decide(&mut d), Err(DecideError::Unsupported));
}

/// Upstream: `lane_host_score_test.zig:162  test "a decision runs on the
/// engine thread: each branch's logits, the tokens read; refusals keep their
/// reason"`.
#[test]
fn a_decision_runs_on_the_engine_thread_and_refusals_keep_their_reason() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let thread = Arc::new(Mutex::new(None));
    let (c, t) = (calls.clone(), thread.clone());
    let host = LaneHost::new(
        core_with(move |fake| {
            fake.score_hook = Some(Box::new(|_, _, _, _| Ok(0.0)));
            fake.decide_hook = Some(Box::new(move |trunk, branches, counts, labels, logits| {
                c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                *t.lock().unwrap() = Some(std::thread::current().id());
                if labels.is_empty() {
                    return Err(BackendDecideError::Refused("no labels to score".into()));
                }
                if trunk.is_empty() {
                    return Err(BackendDecideError::Failed("DeviceLost".into()));
                }
                let mut at = 0;
                for (b, n) in branches.iter().zip(counts) {
                    for i in 0..*n {
                        logits[at + i] = (trunk.len() + b.len() + i) as f64;
                    }
                    at += *n;
                }
                Ok(())
            }));
        }),
        Info { lanes: 1, ..Info::default() },
    )
    .start();
    let mut logits = [0.0f64; 3];
    let mut d = Decision {
        trunk: &[1, 2, 3],
        branches: &[&[4], &[5, 6]],
        counts: &[2, 1],
        labels: &[7, 8, 9],
        logits: &mut logits,
        ..Decision::default()
    };
    host.decide(&mut d).expect("the decision");
    assert_eq!(&*d.logits, [4.0, 5.0, 5.0]);
    assert_eq!(6, d.read);
    assert!(thread.lock().unwrap().unwrap() != std::thread::current().id());
    let mut empty = Decision {
        trunk: &[1],
        branches: &[&[2]],
        counts: &[0],
        ..Decision::default()
    };
    assert_eq!(host.decide(&mut empty), Err(DecideError::Refused));
    assert_eq!("no labels to score", empty.problem);
    let mut lost_logits = [0.0f64; 1];
    let mut lost = Decision {
        trunk: &[],
        branches: &[&[2]],
        counts: &[1],
        labels: &[3],
        logits: &mut lost_logits,
        ..Decision::default()
    };
    assert_eq!(host.decide(&mut lost), Err(DecideError::Failed));
    let pic: &[u8] = b"data:image/png;base64,";
    let pics = [pic];
    let mut pictured_logits = [0.0f64; 1];
    let mut pictured = Decision {
        trunk: &[1],
        pictures: &pics,
        branches: &[&[2]],
        counts: &[1],
        labels: &[3],
        logits: &mut pictured_logits,
        ..Decision::default()
    };
    assert_eq!(host.decide(&mut pictured), Err(DecideError::Refused));
    assert!(pictured.problem.contains("text only"));
    assert_eq!(3, calls.load(std::sync::atomic::Ordering::SeqCst));
    host.stop();
    assert_eq!(host.decide(&mut d), Err(DecideError::Failed));
}

/// Upstream: `lane_host_score_test.zig:195  test "a decision queued behind a
/// closing host fails without running"`.
#[test]
fn a_decision_queued_behind_a_closing_host_fails_without_running() {
    let slot: Arc<Mutex<Option<Arc<LaneHost>>>> = Arc::new(Mutex::new(None));
    let score_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let decide_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (s, sc, dc) = (slot.clone(), score_calls.clone(), decide_calls.clone());
    let host = Arc::new(LaneHost::new(
        core_with(move |fake| {
            fake.score_hook = Some(Box::new(move |_p, _l, logits, _m| {
                sc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let h = s.lock().unwrap().clone().expect("the host");
                lane_host_score::close(&h);
                for v in logits.iter_mut() {
                    *v = 1.0;
                }
                Ok(0.0)
            }));
            fake.decide_hook = Some(Box::new(move |_, _, _, _, _| {
                dc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }));
        }),
        Info { lanes: 1, ..Info::default() },
    ));
    *slot.lock().unwrap() = Some(Arc::clone(&host));
    let asks = vec![
        queued_ask(|_| {}),
        queued_ask(|a| {
            a.kind = AskKind::Decide;
            a.branches = vec![vec![3]];
            a.counts = vec![1];
        }),
    ];
    for a in &asks {
        host.scores.lock().unwrap().asks.push(Arc::clone(a));
    }
    lane_host_score::answer(&host);
    assert_eq!(1, score_calls.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(0, decide_calls.load(std::sync::atomic::Ordering::SeqCst));
    {
        let a = asks[1].lock().unwrap();
        assert!(a.failed && a.done);
    }
}

/// Upstream's stress test (`lane_host_score_stress_test.zig:69`) checks that
/// an asker's wake is not stolen by the lane thread's timed wait. The port
/// answers askers on their own condition variable, so a concurrent asker
/// answered while the lane thread runs is the corresponding walk.
#[test]
fn a_concurrent_asker_is_answered_while_the_lane_thread_idles() {
    let host = LaneHost::new(
        core_with(|fake| {
            fake.score_hook = Some(Box::new(|prompt, labels, logits, mass| {
                for (i, v) in logits.iter_mut().enumerate() {
                    *v = (prompt.len() + labels[i] as usize) as f64;
                }
                Ok(if mass { 1.5 } else { 0.0 })
            }));
        }),
        Info { lanes: 1, ..Info::default() },
    )
    .start();
    let h = Arc::clone(&host);
    let th = std::thread::spawn(move || {
        let prompt = [1u32, 2, 3];
        let labels = [7u32, 9];
        let mut logits = [0.0f64; 2];
        let lse = h.score(&prompt, &labels, &mut logits, true);
        (lse, logits)
    });
    let (lse, logits) = th.join().expect("the asker joins");
    assert_eq!(lse, Ok(1.5));
    assert_eq!(logits, [10.0, 12.0]);
    host.stop();
}
