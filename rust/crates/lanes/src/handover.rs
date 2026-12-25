//! A stream leaving the rounds between two of them and coming back: handed to
//! another driver, taken over, cancelled.
//!
//! Port of `zig/src/core/lanes/handover.zig` (59 lines). `adopt`, `detach` and
//! `discard` already live on [`Engine`]; this module names the upstream entry
//! points and adds the finished-stream `sweep`. Preemption (`preempt.holds`)
//! is not ported yet, so a paused stream is conservatively considered held.

use crate::engine::Engine;
use crate::stream::Stream;
use crate::trail;
use crate::Error;

/// Take over a stream another driver decoded so far: its cache settled, `pending`
/// and `cache_len` set, no drafts held.
///
/// # Safety
///
/// `s` is a live, boxed stream the engine will own until release (crate
/// invariants, lib.rs).
pub unsafe fn adopt<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) -> Result<(), Error> {
    // Safety: as the caller's contract.
    unsafe { e.adopt(s) }
}

/// Give a live stream to another driver between rounds, its round state dropped
/// (`adopt` takes it back); not preempted.
///
/// # Safety
///
/// `s` is a live stream the engine adopted.
pub unsafe fn detach<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) -> bool {
    // Safety: as the caller's contract.
    unsafe { e.detach(s) }
}

/// Release a cancelled stream between rounds: no pending draws or drafts.
///
/// # Safety
///
/// `s` is a live stream the engine adopted.
pub unsafe fn discard<'a>(e: &mut Engine<'a>, s: *mut Stream<'a>) {
    // Safety: as the caller's contract.
    unsafe {
        e.discard(s);
    }
    let _ = sweep(e); // its release may have ended another stream
}

/// Reaps finished streams before the host frees their jobs; tracing failure
/// cannot interrupt cleanup.
///
/// Upstream: `handover.zig:44  pub fn sweep`.
pub fn sweep(e: &mut Engine<'_>) -> Result<(), Error> {
    let mut failure: Option<Error> = None;
    let mut again = true;
    while again {
        again = false;
        let mut i = 0;
        while i < e.live.len() {
            let s = e.live[i];
            // Safety: every live entry is a live boxed stream under the crate
            // invariants.
            if unsafe { (*s).finished } {
                e.live.remove(i);
                if let Err(err) = trail::finish(e, s) {
                    if failure.is_none() {
                        failure = Some(err);
                    }
                }
                // Safety: the stream is finished and leaving the engine.
                unsafe { e.release_for_sweep(s) };
                again = true;
            } else {
                i += 1;
            }
        }
    }
    match failure {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::stream::{Reason, Spec, Stream};
    use crate::FixedClock;

    /// Port-added (upstream `handover_test.zig` drives the fake ring backend,
    /// which the port does not carry): detach drops the round state, adopt takes
    /// the stream back, and discard/sweep release finished streams once.
    #[test]
    fn detach_adopt_discard_and_sweep_keep_the_live_list_once() {
        let cfg = Config::new(
            &Model {
                exact_width: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap();
        let releases = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let r = releases.clone();
        let mut target = Fake::new();
        target.release_hook = Some(Box::new(move || {
            r.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }));
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        let mut a = Box::new(Stream::init(Spec::new("a", &[1, 2, 3], 8)));
        let mut b = Box::new(Stream::init(Spec::new("b", &[2, 3, 4], 8)));
        unsafe { e.add_stream(&mut *a) }.unwrap();
        unsafe { e.add_stream(&mut *b) }.unwrap();
        assert_eq!(e.live.len(), 2);
        // detach drops the round state and adopt restores membership
        unsafe {
            a.rounds = 3;
            a.drop_round_state();
            assert!(detach(&mut e, &mut *a));
        }
        assert_eq!(e.live.len(), 1);
        unsafe { adopt(&mut e, &mut *a) }.unwrap();
        assert_eq!(e.live.len(), 2);
        // discard cancels and releases once
        unsafe { discard(&mut e, &mut *a) };
        assert!(a.finished && a.reason == Reason::Cancelled);
        assert_eq!(releases.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(e.live.len(), 1);
        // sweep reaps a finished stream before the host frees it
        b.finished = true;
        b.reason = Reason::Length;
        sweep(&mut e).unwrap();
        assert_eq!(e.live.len(), 0);
        assert_eq!(releases.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    // --- port-added ring-fake handover walks (upstream handover_test.zig:1-254,
    // where `Fake.ring_len`/`fail_read`/`opening` are driven directly). The peer
    // prefill re-entrancy walk is not mirrored because Rust's `&mut` borrow of
    // the fake during prefill forbids calling `add_stream` from the hook without
    // aliasing the engine; it stays a documented gap.

    use crate::backend::{Backend, Feed};
    use crate::config::Cost;
    use crate::fake;
    use crate::proposer::{Params, SuffixLookup};
    use tensorfold_engine::Sampling;

    const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];

    fn model_with(mtp: bool) -> Config {
        let costs: Vec<Cost> = (1..=16)
            .map(|w| Cost {
                width: w,
                ms: 5.0 + 0.8 * f64::from(w),
            })
            .collect();
        Config::new(
            &Model {
                exact_width: 16,
                gpu_tokens: true,
                mtp,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: &costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                ..Model::default()
            },
            16,
            15,
        )
        .unwrap()
    }

    /// A self-contained engine rig with heap-pinned config, fake and clock so
    /// the test can drop and rebuild its `Engine<'static>` between phases while
    /// still inspecting the fake's ring. Mirrors upstream's raw pointers in the
    /// test module only.
    struct TestRig {
        cfg: *mut Config,
        target: *mut Fake,
        clock: *mut FixedClock,
    }

    impl TestRig {
        fn new(mtp: bool, target: Fake) -> TestRig {
            TestRig {
                cfg: Box::into_raw(Box::new(model_with(mtp))),
                target: Box::into_raw(Box::new(target)),
                clock: Box::into_raw(Box::new(FixedClock::default())),
            }
        }
        fn engine(&mut self) -> Engine<'static> {
            // Safety: the pointers are live heap allocations until Drop, and the
            // engine is dropped before the rig (declaration order in each test).
            unsafe { Engine::init(&*self.cfg, &mut *self.target, &mut *self.clock) }
        }
        fn target(&mut self) -> &mut Fake {
            // Safety: as engine; callers do not hold an engine at the same time.
            unsafe { &mut *self.target }
        }
    }

    impl Drop for TestRig {
        fn drop(&mut self) {
            // Safety: each pointer came from Box::into_raw above and is reclaimed
            // once; no engine remains alive at this point.
            unsafe {
                drop(Box::from_raw(self.cfg));
                drop(Box::from_raw(self.target));
                drop(Box::from_raw(self.clock));
            }
        }
    }

    fn expect_decode(
        prompt: &[u32],
        max_new: u32,
        eos: &[u32],
        sampling: Option<Sampling>,
        s: &Stream<'_>,
    ) {
        let mut history: Vec<u32> = prompt.to_vec();
        let mut reason = Reason::Length;
        while history.len() - prompt.len() < max_new as usize {
            let t = fake::next(&history, sampling, history.len() as u64);
            history.push(t);
            if eos.contains(&t) {
                reason = Reason::Stop;
                break;
            }
        }
        assert_eq!(&history[prompt.len()..], s.emitted());
        assert_eq!(reason, s.reason);
    }

    /// Mirrors `handover_test.zig:58` test "a lone stream handed to another
    /// driver between rounds and back replies as if kept, pipelined or windowed".
    #[test]
    fn lone_stream_handed_between_rounds_and_back_replies_as_if_kept() {
        let samples: [(bool, &[&[u32]]); 3] = [
            (true, &[&P1, &P2]),
            (true, &[&P2]),
            (false, &[&P2]),
        ];
        for (mtp, prompts) in samples {
            let cfg = model_with(mtp);
            let mut target = Fake::new();
            let mut clock = FixedClock::default();
            let mut engine = Engine::init(&cfg, &mut target, &mut clock);
            let mut proposers: Vec<SuffixLookup> = Vec::new();
            let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
            for (k, prompt) in prompts.iter().enumerate() {
                let p = SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap();
                let drafts = !(k == 0 && prompts.len() == 2);
                let max_new = if k == 1 && prompts.len() == 2 { 6 } else if mtp { 40 } else { 60 };
                let s = Stream::init(Spec {
                    eos: &[96],
                    drafts,
                    proposer: Some(Box::new(p)),
                    sampling: None,
                    ..Spec::new("s", prompt, max_new)
                });
                proposers.push(SuffixLookup::new(Params::default()).unwrap());
                streams.push(Box::new(s));
                let ptr: *mut Stream<'_> = &mut **streams.last_mut().unwrap();
                unsafe { engine.add_stream(ptr) }.unwrap();
            }
            let mut handed = 0usize;
            let mut settle = false;
            while engine.active_count() > 0 {
                engine.step().unwrap();
                if engine.live.len() != 1 {
                    continue;
                }
                if settle {
                    settle = false;
                    continue;
                }
                let s = engine.live[0];
                if !unsafe { engine.detach(s) } {
                    continue;
                }
                handed += 1;
                unsafe { engine.adopt(s) }.unwrap();
                settle = true;
            }
            assert!(handed > 0);
            for (k, prompt) in prompts.iter().enumerate() {
                let max_new = if k == 1 && prompts.len() == 2 { 6 } else if mtp { 40 } else { 60 };
                let drafts = !(k == 0 && prompts.len() == 2);
                let _ = drafts;
                expect_decode(prompt, max_new, &[96], None, &streams[k]);
            }
            let _ = &mut proposers;
            drop(streams);
        }
    }

    /// Mirrors `handover_test.zig:111` test "a stream another driver opened and
    /// hands to the lane core replies as its one-token decode".
    #[test]
    fn stream_another_driver_opened_and_handed_to_the_core_replies_as_decode() {
        for mtp in [true, false] {
            let cfg = model_with(mtp);
            let mut target = Fake::new();
            let mut clock = FixedClock::default();
            let mut s = Box::new(Stream::init(Spec {
                eos: &[96],
                drafts: true,
                proposer: Some(Box::new(
                    SuffixLookup::new(Params {
                        min_match: 4,
                        ..Params::default()
                    })
                    .unwrap(),
                )),
                ..Spec::new("s", &P2, 40)
            }));
            let _ = unsafe { Backend::opening(&mut target, &mut *s as *mut Stream<'_>) }.unwrap();
            s.pending = s.context.last().copied();
            s.cache_len = s.prompt_len as u64;
            let mut engine = Engine::init(&cfg, &mut target, &mut clock);
            let ptr: *mut Stream<'_> = &mut *s;
            unsafe { engine.adopt(ptr) }.unwrap();
            while engine.active_count() > 0 {
                engine.step().unwrap();
            }
            expect_decode(&P2, 40, &[96], None, &s);
            drop(engine);
            drop(s);
        }
    }

    /// Mirrors `handover_test.zig:181` test "a cancelled stream retires the draw
    /// it left queued".
    #[test]
    fn cancelled_stream_retires_its_queued_draw() {
        let mut target = Fake::new();
        target.ring_len = Some(2);
        let mut rig = TestRig::new(false, target);
        let mut a = Box::new(Stream::init(Spec {
            eos: &[96],
            proposer: Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("a", &P1, 40)
        }));
        {
            let mut engine = rig.engine();
            unsafe { engine.add_stream(&mut *a as *mut Stream<'_>) }.unwrap();
            assert!(a.inflight.is_some());
            unsafe { engine.discard(&mut *a as *mut Stream<'_>) };
        }
        assert_eq!(rig.target().ring_held(), 0);
        let mut b = Box::new(Stream::init(Spec {
            eos: &[96],
            proposer: Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("b", &P2, 6)
        }));
        {
            let mut engine = rig.engine();
            unsafe { engine.add_stream(&mut *b as *mut Stream<'_>) }.unwrap();
            while engine.active_count() > 0 {
                engine.step().unwrap();
            }
        }
        expect_decode(&P2, 6, &[96], None, &b);
    }

    /// Mirrors `handover_test.zig:205` test "a failed read of the queued draw
    /// still frees the ring's slot".
    #[test]
    fn failed_read_of_queued_draw_still_frees_ring_slot() {
        let mut target = Fake::new();
        target.ring_len = Some(2);
        let mut rig = TestRig::new(false, target);
        let mut a = Box::new(Stream::init(Spec {
            eos: &[96],
            proposer: Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("a", &P1, 40)
        }));
        let handle;
        {
            let mut engine = rig.engine();
            unsafe { engine.add_stream(&mut *a as *mut Stream<'_>) }.unwrap();
            handle = a.inflight;
        }
        rig.target().fail_read = handle;
        {
            let mut engine = rig.engine();
            unsafe { engine.discard(&mut *a as *mut Stream<'_>) };
        }
        assert_eq!(rig.target().ring_held(), 0);
        let mut b = Box::new(Stream::init(Spec {
            eos: &[96],
            proposer: Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("b", &P2, 6)
        }));
        {
            let mut engine = rig.engine();
            unsafe { engine.add_stream(&mut *b as *mut Stream<'_>) }.unwrap();
            while engine.active_count() > 0 {
                engine.step().unwrap();
            }
        }
        expect_decode(&P2, 6, &[96], None, &b);
    }

    /// Mirrors `handover_test.zig:229` test "a release retires its own draw and
    /// leaves another stream's pending one".
    #[test]
    fn release_retires_its_own_draw_and_leaves_another_pending() {
        let mut target = Fake::new();
        target.ring_len = Some(4);
        let mut rig = TestRig::new(false, target);
        let mut a = Box::new(Stream::init(Spec {
            eos: &[96],
            proposer: Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("a", &P1, 40)
        }));
        let mut b = Box::new(Stream::init(Spec {
            eos: &[96],
            proposer: Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .unwrap(),
            )),
            ..Spec::new("b", &P2, 40)
        }));
        {
            let mut engine = rig.engine();
            unsafe { engine.add_stream(&mut *a as *mut Stream<'_>) }.unwrap();
            unsafe { engine.add_stream(&mut *b as *mut Stream<'_>) }.unwrap();
        }
        assert_eq!(rig.target().ring_held(), 2);
        {
            let mut engine = rig.engine();
            unsafe { engine.discard(&mut *a as *mut Stream<'_>) };
        }
        assert_eq!(rig.target().ring_held(), 1);
        {
            let mut engine = rig.engine();
            unsafe { engine.discard(&mut *b as *mut Stream<'_>) };
        }
        assert_eq!(rig.target().ring_held(), 0);
        let _ = Feed::Value(0);
    }

}
