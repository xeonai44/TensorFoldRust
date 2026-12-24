//! Slow readers: a stream whose client is `limit` tokens behind sits out
//! rounds; one stalled past `stall_ns` ends.
//!
//! Port of `zig/src/core/lane_host_backlog.zig` (94 lines). The host watches
//! every admitted stream before its round; a held stream is paused at `limit`
//! unread tokens and resumes at half, while a stalled one gets a cancel queued
//! just like a disconnect.

use crate::lane_host::{Job, LaneHost};
use crate::stream::Mode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// How far a streamed reply's reader may fall behind before its stream sits
/// out rounds, and how long a held stream may go with no read before cancel.
///
/// Upstream: `lane_host_backlog.zig:6  pub const Limits`.
pub struct Limits {
    /// A streamed reply's unread tokens at which its stream sits out rounds;
    /// it runs again at half.
    pub limit: u32,
    /// A held stream whose client reads nothing this long is cancelled.
    pub stall_ns: i128,
    /// Streams held so far (counted on the engine thread).
    pub pauses: AtomicU64,
    /// Streams cancelled for a stalled reader.
    pub stalls: AtomicU64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            limit: 1024,
            stall_ns: 60 * 1_000_000_000,
            pauses: AtomicU64::new(0),
            stalls: AtomicU64::new(0),
        }
    }
}

impl Limits {
    /// Limits with an unread threshold and stall timeout.
    pub fn new(limit: u32, stall_ns: i128) -> Limits {
        Limits {
            limit,
            stall_ns,
            ..Limits::default()
        }
    }
}

/// One job's hold (engine thread only): this host paused its stream; at
/// `since` its client had `seen` tokens unread.
///
/// Upstream: `lane_host_backlog.zig:14  pub const Watch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Watch {
    pub held: bool,
    pub since: i128,
    pub seen: u32,
    pub stalled: bool,
}

/// A turn's started streams: held for their readers, and free to run (a
/// backend's own pause is neither).
///
/// Upstream: `lane_host_backlog.zig:17  pub const Count`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub held: usize,
    pub running: usize,
}

fn clock(now: &mut Option<i128>) -> i128 {
    if let Some(t) = *now {
        return t;
    }
    let t = crate::rows_io::now_ns();
    *now = Some(t);
    t
}

/// Before each turn (engine thread): hold readers behind, release caught-up
/// ones, cancel stalled; all held: wait 2 ms.
///
/// Upstream: `lane_host_backlog.zig:21  pub fn step`.
pub fn step(h: &LaneHost) {
    let c = watch(h, None);
    if c.held == 0 || c.running > 0 {
        return;
    }
    let (shared, wake) = &**h.shared_handle();
    let g = shared.lock().unwrap_or_else(|e| e.into_inner());
    // an arrival or a cancel signals `wake`; a queued request that cannot be
    // admitted no longer spins the loop
    if g.cancels.is_empty() && !g.closing {
        let _ = wake.wait_timeout(g, Duration::from_millis(2));
    }
}

/// Holds and releases the admitted jobs' streams by their readers' unread
/// tokens, at `at` (None: the clock's now).
///
/// Upstream: `lane_host_backlog.zig:31  pub fn watch`.
pub fn watch(h: &LaneHost, at: Option<i128>) -> Count {
    let lim = h.unread_limits();
    let jobs = h.lock().admitted.clone();
    let mut c = Count::default();
    let mut now = at;
    // `admitted` changes only on the engine thread: the scan takes the job
    // locks one at a time
    for job in jobs {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        if !j.started {
            continue;
        }
        let id = j.id;
        let Job {
            request,
            stream,
            backlog: w,
            ..
        } = &mut *j;
        let n = request
            .unread
            .as_ref()
            .map_or(0, |u| u.load(Ordering::Relaxed));
        let Some(stream) = stream.as_mut() else {
            continue;
        };
        if stream.finished {
            continue;
        }
        if !w.held {
            if stream.paused {
                continue; // its backend's own pause (a larger session to free): not this host's
            }
            if n < lim.limit {
                c.running += 1;
                continue;
            }
            if stream.inflight.is_some() {
                stream.mode = Some(Mode::Drain); // its next round lands the step it queued ahead and queues none
                c.running += 1;
                continue;
            }
            stream.paused = true;
            *w = Watch {
                held: true,
                since: clock(&mut now),
                seen: n,
                stalled: false,
            };
            lim.pauses.fetch_add(1, Ordering::Relaxed);
            c.held += 1;
            continue;
        }
        if n <= lim.limit / 2 {
            stream.paused = false;
            w.held = false;
            c.running += 1;
            continue;
        }
        c.held += 1;
        let t = clock(&mut now);
        if n < w.seen {
            w.seen = n; // its client read: the stall's clock starts again
            w.since = t;
        }
        if w.stalled || t - w.since < lim.stall_ns {
            continue;
        }
        drop(j);
        h.lock().cancels.push(id);
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.backlog.stalled = true; // take_cancels ends it as a disconnect's cancel does, and frees its lane
        lim.stalls.fetch_add(1, Ordering::Relaxed);
    }
    c
}

/// Whether `job`'s reader is `limit` tokens behind: the lone driver hands such
/// a stream back for the host to hold.
///
/// Upstream: `lane_host_backlog.zig:86  pub fn behind`.
pub fn behind(h: &LaneHost, job: &Job) -> bool {
    let Some(unread) = job.request.unread.as_ref() else {
        return false;
    };
    unread.load(Ordering::Relaxed) >= h.unread_limits().limit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_host::LaneHost;
    use crate::stream::{Spec, Stream};
    use std::sync::atomic::{AtomicU32, Ordering};
    use tensorfold_engine::Request;

    const P1: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

    /// Upstream: `lane_host_backlog_test.zig:302  test "slow readers: the host
    /// lifts only its own holds, lands a queued step first and releases at half
    /// the limit"`.
    #[test]
    fn the_host_lifts_only_its_own_holds_lands_a_queued_step_first_and_releases_at_half_the_limit() {
        let mut host = LaneHost::test_host(1);
        host.set_unread_limits(Limits {
            limit: 8,
            stall_ns: 100,
            ..Limits::default()
        });
        let unread = std::sync::Arc::new(AtomicU32::new(0));
        let req = Box::new(Request {
            prompt: Box::leak(P1.to_vec().into_boxed_slice()),
            max_tokens: 40,
            unread: Some(unread.clone()),
            ..Request::default()
        });
        let job = host.test_job_with_stream(7, req, Box::new(Stream::init(Spec::new("a", Box::leak(P1.to_vec().into_boxed_slice()), 40))));
        host.lock().admitted.push(job.clone());
        let _clear = |h: &LaneHost| {
            h.lock().admitted.clear();
        };
        {
            let mut j = job.lock().unwrap();
            let s = j.stream.as_mut().unwrap();
            // its backend's pause (a larger session to free) stays, with the reader caught up or behind
            s.paused = true;
        }
        let _ = watch(&host, Some(0));
        {
            let j = job.lock().unwrap();
            let s = j.stream.as_ref().unwrap();
            assert!(s.paused && !j.backlog.held);
        }
        unread.store(8, Ordering::Relaxed);
        assert_eq!(0, watch(&host, Some(0)).held);
        {
            let j = job.lock().unwrap();
            let s = j.stream.as_ref().unwrap();
            assert!(s.paused && !j.backlog.held);
        }
        // the backend lifts it with a step queued ahead: that step lands in the
        // stream's next round, before any hold
        {
            let mut j = job.lock().unwrap();
            let s = j.stream.as_mut().unwrap();
            s.paused = false;
            s.inflight = Some(3);
        }
        let _ = watch(&host, Some(0));
        {
            let j = job.lock().unwrap();
            let s = j.stream.as_ref().unwrap();
            assert!(!s.paused && s.mode == Some(Mode::Drain));
        }
        job.lock().unwrap().stream.as_mut().unwrap().inflight = None;
        assert_eq!(1, watch(&host, Some(10)).held);
        {
            let j = job.lock().unwrap();
            assert!(j.stream.as_ref().unwrap().paused && j.backlog.held);
        }
        assert_eq!(1, host.unread_limits().pauses.load(Ordering::Relaxed));
        // a read restarts the stall's clock; the hold lasts until half the limit is left
        unread.store(5, Ordering::Relaxed);
        let _ = watch(&host, Some(90));
        let _ = watch(&host, Some(150));
        assert!(job.lock().unwrap().stream.as_ref().unwrap().paused);
        assert!(host.lock().cancels.is_empty());
        unread.store(4, Ordering::Relaxed);
        assert_eq!(1, watch(&host, Some(150)).running);
        {
            let j = job.lock().unwrap();
            assert!(!j.stream.as_ref().unwrap().paused && !j.backlog.held);
        }
        // held again and read no more: one cancel, named once
        unread.store(9, Ordering::Relaxed);
        let _ = watch(&host, Some(1000));
        let _ = watch(&host, Some(1100));
        let _ = watch(&host, Some(1200));
        assert_eq!(host.lock().cancels.as_slice(), &[7u64]);
        assert_eq!(1, host.unread_limits().stalls.load(Ordering::Relaxed));
        _clear(&host);
    }

    /// Upstream: `lane_host_backlog.zig:86  behind` — a reader at or past the
    /// limit asks the lone driver to hand the stream back.
    #[test]
    fn behind_reads_the_request_unread_counter_against_the_limit() {
        let mut host = LaneHost::test_host(1);
        host.set_unread_limits(Limits::new(8, 100));
        let unread = std::sync::Arc::new(AtomicU32::new(7));
        let req = Box::new(Request {
            unread: Some(unread.clone()),
            ..Request::default()
        });
        let job = host.test_job(1, req);
        {
            let j = job.lock().unwrap();
            assert!(!behind(&host, &j));
        }
        unread.store(8, Ordering::Relaxed);
        {
            let j = job.lock().unwrap();
            assert!(behind(&host, &j));
        }
        let req = Box::new(Request::default());
        let job = host.test_job(2, req);
        {
            let j = job.lock().unwrap();
            assert!(!behind(&host, &j));
        }
    }

    // ------------------------------------------------------------------
    // Live slow-reader walks over the fake backend (upstream
    // `lane_host_backlog_test.zig:156`, `:169`, `:255`).

    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason};

    #[derive(Clone)]
    struct Reader {
        tokens: Arc<Mutex<Vec<u32>>>,
        unread: Arc<AtomicU32>,
        most: Arc<AtomicU32>,
        done: Arc<Mutex<Option<Reason>>>,
        eager: bool,
    }

    impl Reader {
        fn new(eager: bool) -> Reader {
            Reader {
                tokens: Arc::new(Mutex::new(Vec::new())),
                unread: Arc::new(AtomicU32::new(0)),
                most: Arc::new(AtomicU32::new(0)),
                done: Arc::new(Mutex::new(None)),
                eager,
            }
        }
        fn request(&self, prompt: &'static [u32], max: u32) -> Box<Request<'static>> {
            Box::new(Request {
                prompt,
                max_tokens: max,
                unread: Some(self.unread.clone()),
                ..Request::default()
            })
        }
        fn count(&self) -> usize {
            self.tokens.lock().unwrap().len()
        }
        fn finished(&self) -> Option<Reason> {
            *self.done.lock().unwrap()
        }
        fn wait(&self) -> Reason {
            let until = Instant::now() + Duration::from_secs(10);
            loop {
                if let Some(r) = self.finished() {
                    return r;
                }
                assert!(Instant::now() < until, "RequestTimedOut");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        /// A slow client: two tokens every `ms` milliseconds until its reply ends.
        fn trickle(&self, ms: u64) {
            while self.finished().is_none() {
                std::thread::sleep(Duration::from_millis(ms));
                let n = self.unread.load(Ordering::Acquire).min(2);
                self.unread.fetch_sub(n, Ordering::AcqRel);
            }
        }
        fn tokens(&self) -> Vec<u32> {
            self.tokens.lock().unwrap().clone()
        }
    }

    impl EventSink for Reader {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            match e {
                Event::Tokens(t) => {
                    self.tokens.lock().unwrap().extend_from_slice(t);
                    let now = self
                        .unread
                        .fetch_add(t.len() as u32, Ordering::AcqRel)
                        + t.len() as u32;
                    self.most.fetch_max(now, Ordering::AcqRel);
                    if self.eager {
                        self.unread.fetch_sub(t.len() as u32, Ordering::AcqRel);
                    }
                }
                Event::Finished(f) => *self.done.lock().unwrap() = Some(f.reason),
                _ => {}
            }
        }
    }

    fn core_for_test() -> crate::engine::Engine<'static> {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        crate::engine::Engine::init(cfg, fake, clock)
    }

    const L1: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

    /// One request with an eager reader on its own host: the reference reply.
    fn reference(prompt: &'static [u32], max: u32) -> Vec<u32> {
        let host = LaneHost::new(core_for_test(), Info::default()).start();
        let r = Reader::new(true);
        host.submit(1, r.request(prompt, max), Box::new(r.clone()))
            .expect("the queue");
        assert_eq!(Reason::Length, r.wait());
        let out = r.tokens();
        host.stop();
        out
    }

    /// Upstream: `lane_host_backlog_test.zig:156  test "slow readers: a normal
    /// reader never pauses, even with a small limit"`.
    #[test]
    fn a_normal_reader_never_pauses_even_with_a_small_limit() {
        let host = LaneHost::new(core_for_test(), Info::default())
            .with_unread_limits(Limits::new(8, 60 * 1_000_000_000))
            .start();
        let r = Reader::new(true);
        host.submit(1, r.request(&L1, 200), Box::new(r.clone()))
            .expect("the queue");
        assert_eq!(Reason::Length, r.wait());
        assert_eq!(0, host.unread_limits().pauses.load(Ordering::Relaxed));
        assert_eq!(200, r.count());
        host.stop();
    }

    /// Upstream: `lane_host_backlog_test.zig:169  test "slow readers: the
    /// backlog stays within a round of the limit and the text is a fast
    /// reader's, byte for byte"`.
    #[test]
    fn the_backlog_stays_within_a_round_of_the_limit_and_the_text_is_a_fast_readers() {
        let fast = reference(&L1, 200);
        let limit = 8;
        let host = LaneHost::new(core_for_test(), Info::default())
            .with_unread_limits(Limits::new(limit, 60 * 1_000_000_000))
            .start();
        let r = Reader::new(false);
        host.submit(1, r.request(&L1, 200), Box::new(r.clone()))
            .expect("the queue");
        let trickle = r.clone();
        let t = std::thread::spawn(move || trickle.trickle(1));
        assert_eq!(Reason::Length, r.wait());
        t.join().unwrap();
        assert!(host.unread_limits().pauses.load(Ordering::Relaxed) > 0);
        // the limit, plus at most the one round that crossed it (the config's
        // width, 8) and one queued step
        assert!(r.most.load(Ordering::Acquire) <= limit + 8 + 1);
        assert_eq!(fast, r.tokens());
        host.stop();
    }

    /// Upstream: `lane_host_backlog_test.zig:255  test "slow readers: a reader
    /// stalled past the timeout is cancelled as a disconnect is"`.
    #[test]
    fn a_reader_stalled_past_the_timeout_is_cancelled_as_a_disconnect_is() {
        let host = LaneHost::new(core_for_test(), Info::default())
            .with_unread_limits(Limits::new(8, 50 * 1_000_000))
            .start();
        let stuck = Reader::new(false);
        host.submit(1, stuck.request(&L1, 10_000), Box::new(stuck.clone()))
            .expect("the queue");
        assert_eq!(Reason::Cancelled, stuck.wait());
        assert!(stuck.count() < 10_000);
        assert_eq!(1, host.unread_limits().stalls.load(Ordering::Relaxed));
        host.stop();
    }
}
