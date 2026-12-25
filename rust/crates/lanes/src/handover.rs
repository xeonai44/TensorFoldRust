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
}
