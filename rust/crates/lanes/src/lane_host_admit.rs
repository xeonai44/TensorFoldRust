//! Which queued request a lane host admits next: the head, or one behind a
//! head that waits for pool room.
//!
//! Port of `zig/src/core/lane_host_admit.zig` (254 lines). Upstream holds the
//! host mutex while `pick`/`chooseAt` inspect raw `*Job` entries; the Rust
//! port holds the shared list lock while reading each `Arc<Mutex<Job>>` and
//! uses a boxed `Admit` predicate where upstream stores `Info.admit`'s
//! ctx/vtable pair. The batched multi-admission path (`batches`/`many`) waits
//! on the ported engine's shared prefill batch (no `batchesPrompts` or
//! `addStreams` yet), so `batches` reports false and `many` is not entered.

use std::sync::{Arc, Mutex};

use crate::lane_host::{Job, LaneHost, Shared};
use crate::lane_host_fetch as fetch;
use crate::lane_host_ledger as ledger;
use crate::lane_host_pressure as pressure;
use crate::lane_host_prefix as prefix;
use tensorfold_core::wait_reason::Wait;
use tensorfold_engine::{Reason, Stats};

/// One admission fit predicate (upstream `Info.admit`'s `fits(ctx, prompt, max_tokens)`).
pub trait Admit: Send + Sync {
    fn fits(&self, prompt: u32, max_tokens: u32) -> bool;
}

impl<F> Admit for F
where
    F: Fn(u32, u32) -> bool + Send + Sync,
{
    fn fits(&self, prompt: u32, max_tokens: u32) -> bool {
        self(prompt, max_tokens)
    }
}

/// The queued job to admit (its index), or None to hold, each job held stores
/// why; the caller holds the lock.
///
/// Upstream: `lane_host_admit.zig:13  pub fn pick`.
pub(crate) fn pick_locked(h: &LaneHost, shared: &Shared) -> Option<usize> {
    let lanes_now = h
        .info
        .lanes
        .min(h.memory_lanes().unwrap_or(h.info.lanes as usize) as u32);
    if shared.queued.is_empty() || shared.admitted.len() >= lanes_now as usize {
        hold_locked(shared, Wait::EngineBusy);
        return None;
    }
    prefix::release_locked(h, shared);
    let now = if h.priority_age_ns() > 0 {
        crate::rows_io::now_ns()
    } else {
        0
    };
    loop {
        let at = choose_at_locked(h, shared, now)?;
        let queued = Arc::clone(&shared.queued[at]);
        if !prefix::waits_locked(h, shared, &queued) {
            return Some(at);
        }
        queued.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = Wait::PrefixCut;
    }
}

/// `pick` taking the host's lock itself (the tests' and callers' entry).
///
/// Upstream: `lane_host_admit.zig:13  pub fn pick` (the caller's lock is taken
/// here instead of by the caller).
pub fn pick(h: &LaneHost) -> Option<usize> {
    if pressure::holds(h) {
        hold(h, Wait::MemoryPressure);
        return None;
    }
    if h.lock().disk.holding() {
        return None;
    }
    fetch::queue(h);
    let shared = h.lock();
    pick_locked(h, &shared)
}

/// Every queued job waits for `why`; no job is picked.
///
/// Upstream: `lane_host_admit.zig:30  fn hold`.
fn hold(h: &LaneHost, why: Wait) -> Option<usize> {
    let shared = h.lock();
    hold_locked(&shared, why);
    None
}

fn hold_locked(shared: &Shared, why: Wait) {
    for job in &shared.queued {
        job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = why;
    }
}

/// Whether queued `job` is passed over: it waits for another fill's cut or for
/// its disk state's read.
///
/// Upstream: `lane_host_admit.zig:36  fn passed`.
fn passed(h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
    passed_for(h, job).is_some()
}

/// What queued `job` is passed over for (None: it is not).
///
/// Upstream: `lane_host_admit.zig:41  fn passedFor`.
fn passed_for(h: &LaneHost, job: &Arc<Mutex<Job>>) -> Option<Wait> {
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    if prefix::waiting(&j) {
        return Some(Wait::PrefixCut);
    }
    if fetch::held(h, &j) {
        return Some(Wait::StateRead);
    }
    None
}

/// Whether every queued request waits for a cut or a read: an idle engine
/// sleeps until a read wakes it.
///
/// Upstream: `lane_host_admit.zig:48  pub fn holds`.
pub fn holds(h: &LaneHost) -> bool {
    let shared = h.lock();
    holds_locked(h, &shared)
}

pub(crate) fn holds_locked(h: &LaneHost, shared: &Shared) -> bool {
    !shared.queued.is_empty() && shared.queued.iter().all(|j| passed(h, j))
}

/// The head, or one behind a head that waits for pool room, passing over
/// prefix and read waiters.
///
/// Upstream: `lane_host_admit.zig:54  fn chooseAt`.
fn choose_at_locked(h: &LaneHost, shared: &Shared, now: i128) -> Option<usize> {
    let mut ordinary: Option<usize> = None;
    for (i, job) in shared.queued.iter().enumerate() {
        if let Some(reason) = passed_for(h, job) {
            job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = reason;
        } else {
            ordinary = Some(i);
            break;
        }
    }
    let ordinary = ordinary?;
    let first = promoted_locked(h, shared, now, ordinary);
    let priced = ledger::priced(h);
    let has_admit = h.admit.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    if !has_admit && !priced {
        return Some(first);
    }
    // alone: the whole pool is free (kept prefixes give their blocks back); a
    // ledger counts leases, not live streams
    let alone = if priced {
        !ledger::outstanding(h)
    } else {
        h.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_count()
            == 0
    };
    if alone {
        return Some(first);
    }
    let head = &shared.queued[first];
    if fits(h, head) {
        return Some(first);
    }
    let room: Wait = if priced {
        Wait::LedgerBytes
    } else {
        Wait::PoolRoom
    };
    let waits_since = {
        let mut hj = head.lock().unwrap_or_else(|e| e.into_inner());
        hj.wait_reason = room;
        if hj.waits_since.is_none() {
            hj.waits_since = Some(shared.admissions);
        }
        hj.waits_since.unwrap_or(shared.admissions)
    };
    let rest = if h.priority_age_ns() <= 0 {
        first + 1
    } else {
        0
    };
    // it waits on the streams admitted before it waited: while one runs, later
    // requests that fit go first; then none do
    let waits_on_older = shared
        .admitted
        .iter()
        .any(|j| j.lock().unwrap_or_else(|e| e.into_inner()).seq < waits_since);
    if waits_on_older {
        for (i, j2) in shared.queued.iter().enumerate().skip(rest) {
            if i == first {
                continue;
            }
            let reason = passed_for(h, j2).unwrap_or(if fits(h, j2) {
                return Some(i);
            } else {
                room
            });
            j2.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = reason;
        }
        return None;
    }
    // the rest stay behind the head that waits for room
    for (i, j2) in shared.queued.iter().enumerate().skip(rest) {
        if i != first {
            let reason = passed_for(h, j2).unwrap_or(room);
            j2.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = reason;
        }
    }
    None
}

/// Whether `job` fits now: the host's ledger when it has one, else the
/// family's own pool.
///
/// Upstream: `lane_host_admit.zig:84  fn fits`.
fn fits(h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
    if ledger::priced(h) {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        return ledger::fits(h, &j);
    }
    let admit = h.admit.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(admit) = admit else {
        return true;
    };
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    admit.fits(j.request.prompt.len() as u32, j.request.max_tokens)
}

/// The oldest eligible background job past the opt-in age that came before the
/// ordinary head, else that head.
///
/// Upstream: `lane_host_admit.zig:91  fn promoted`.
fn promoted_locked(h: &LaneHost, shared: &Shared, now: i128, ordinary: usize) -> usize {
    let age = h.priority_age_ns();
    if age <= 0 {
        return ordinary;
    }
    // only one submitted before the head may pass it: later arrivals never do,
    // so every request is reached in time
    let head_submitted = shared.queued[ordinary]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .submitted;
    for (i, j) in shared.queued.iter().enumerate().skip(ordinary) {
        let (background, submitted) = {
            let g = j.lock().unwrap_or_else(|e| e.into_inner());
            (g.request.background, g.submitted)
        };
        if !background || now - submitted < age || submitted >= head_submitted {
            continue;
        }
        if let Some(reason) = passed_for(h, j) {
            j.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = reason;
        } else {
            return i;
        }
    }
    ordinary
}

/// TENSORFOLD_PRIORITY_AGE_MS in nanoseconds; 0 keeps foreground-first FIFO.
///
/// Upstream: `lane_host_admit.zig:103  pub fn ageFromEnv`.
pub fn age_from_env() -> i128 {
    age_from_env_with(&crate::lane_host_fill::process_env)
}

/// `ageFromEnv` over a supplied environment reader.
pub fn age_from_env_with(get: &dyn Fn(&str) -> Option<String>) -> i128 {
    let ms = get("TENSORFOLD_PRIORITY_AGE_MS")
        .and_then(|t| {
            let s = t.trim_matches(|c| c == ' ' || c == '\t');
            if s.is_empty() || !s.as_bytes()[0].is_ascii_digit() {
                return None;
            }
            s.parse::<u32>().ok()
        })
        .unwrap_or(0);
    i128::from(ms) * crate::lane_host_prefix::NS_PER_MS
}

/// Whether to admit several at once: prompts batch (beside chunked fills up to
/// many_rows), two wait, two lanes free.
///
/// Upstream: `lane_host_admit.zig:109  pub fn batches`. The ported engine has
/// no `batchesPrompts`/`prefill_many` batch admission yet, so this is false.
pub fn batches(_h: &LaneHost) -> bool {
    false
}

/// The next queued request a lane is free for, removed from the queue and
/// placed on the admitted list (upstream `takeJob`, lane_host.zig:380); None
/// when none may go, and `Failed` when it was finished instead.
///
/// Upstream: `lane_host_admit.zig:13  pub fn pick` + `lane_host.zig:380
/// pub fn takeJob`.
pub(crate) enum Taken {
    None,
    Failed,
    Job(Arc<Mutex<Job>>),
}

pub(crate) fn take_job(h: &Arc<LaneHost>) -> Taken {
    // Under memory pressure a running stream holds admission: nothing starts
    // or is read ahead (lane_host_admit.zig:14).
    if pressure::holds(h) {
        hold(h, Wait::MemoryPressure);
        return Taken::None;
    }
    // A flush waits for the requests in flight (lane_host_admit.zig:15).
    if h.lock().disk.holding() {
        return Taken::None;
    }
    // disk states read ahead for queued requests, a lane free or not
    // (lane_host_admit.zig:16).
    fetch::queue(h);
    let mut shared = h.lock();
    if let Some(at) = pick_locked(h, &shared) {
        // A request past the whole budget alone fails with the ledger's words
        // instead of waiting forever (lane_host.takeJob's ledger.never).
        let past_whole = {
            let j = shared.queued[at].lock().unwrap_or_else(|e| e.into_inner());
            ledger::never(h, &j)
        };
        if past_whole {
            let job = shared.queued.remove(at);
            drop(shared);
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            crate::lane_host_load::failed(h, crate::lane_host_load::Failure::PromptTooLarge);
            h.release_lease(&mut j);
            crate::lane_host::emit_finished(
                &mut j,
                Reason::Failed,
                Stats::default(),
                crate::lane_host_ledger::TOO_BIG,
            );
            return Taken::Failed;
        }
        // Bytes before any stream: the job stays queued when they do not fit.
        let promised = {
            let mut j = shared.queued[at].lock().unwrap_or_else(|e| e.into_inner());
            let ok = ledger::promise(h, &mut j);
            if !ok {
                j.wait_reason = Wait::LedgerBytes;
            }
            ok
        };
        if !promised {
            return Taken::None;
        }
        let job = shared.queued.remove(at);
        {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            j.wait_reason = Wait::EngineBusy;
            if j.admitted_ns.is_none() {
                j.admitted_ns = Some(crate::rows_io::now_ns());
            }
            j.seq = shared.admissions;
        }
        shared.admissions += 1;
        shared.admitted.push(Arc::clone(&job));
        return Taken::Job(job);
    }
    Taken::None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use crate::stream::{Spec, Stream};
        use std::sync::{Arc, Mutex as StdMutex};
    use std::time::Duration;
    use tensorfold_engine::{
        Engine as _, Event, EventSink, Id, Info, Reason as ApiReason, Request,
    };

    struct Boxed(Arc<StdMutex<BoxedInner>>);

    #[derive(Default)]
    struct BoxedInner {
        done: Option<ApiReason>,
        message: String,
        tokens: usize,
    }

    impl Boxed {
        fn new() -> Boxed {
            Boxed(Arc::new(StdMutex::new(BoxedInner::default())))
        }
        fn clone_boxed(&self) -> Boxed {
            Boxed(Arc::clone(&self.0))
        }
        fn state(&self) -> (usize, Option<ApiReason>) {
            let g = self.0.lock().unwrap();
            (g.tokens, g.done)
        }
        fn wait_for(&self, ms: usize) -> Option<ApiReason> {
            for _ in 0..ms {
                if let (_, Some(r)) = self.state() {
                    return Some(r);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            self.state().1
        }
        fn starts_within(&self, ms: usize) -> bool {
            for _ in 0..ms {
                if self.state().0 > 0 {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            self.state().0 > 0
        }
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.0.lock().unwrap();
            match e {
                Event::Tokens(t) => g.tokens += t.len(),
                Event::Finished(f) => {
                    g.done = Some(f.reason);
                    g.message = f.message;
                }
                _ => {}
            }
        }
    }

    fn core_with(setup: impl FnOnce(&mut Fake)) -> (crate::engine::Engine<'static>, *mut Fake) {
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
        setup(fake);
        let ptr: *mut Fake = fake;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        (crate::engine::Engine::init(cfg, fake, clock), ptr)
    }

    fn leaked(tokens: &[u32]) -> &'static [u32] {
        Box::leak(tokens.to_vec().into_boxed_slice())
    }

    fn req(prompt: &'static [u32], max_tokens: u32, background: bool) -> Box<Request<'static>> {
        Box::new(Request {
            prompt,
            max_tokens,
            background,
            ..Request::default()
        })
    }

    /// Upstream: `lane_host_admit.zig:170  test "priority aging: default FIFO, threshold, prefix holds and pool room"`.
    #[test]
    fn priority_aging_default_fifo_threshold_prefix_holds_and_pool_room() {
        let (core, _fake) = core_with(|_| {});
        let host = LaneHost::new(core, Info {
            lanes: 2,
            ..Info::default()
        });
        let foreground = req(leaked(&[1, 2, 3]), 1, false);
        let background = req(leaked(&[4, 5, 6]), 1, true);
        let long_prompt: &'static [u32] = leaked(&[7u32; 64]);
        let first = host.test_job(1, foreground);
        let aged = host.test_job(2, background);
        let young = host.test_job(3, req(leaked(&[4, 5, 6]), 1, true));
        {
            let mut f = first.lock().unwrap();
            f.submitted = 95 * 1_000_000_000;
            f.request.background = false;
        }
        {
            let mut a = aged.lock().unwrap();
            a.submitted = 60 * 1_000_000_000;
            a.request.background = true;
        }
        {
            let mut y = young.lock().unwrap();
            y.submitted = 90 * 1_000_000_000;
            y.request.background = true;
        }
        {
            let mut shared = host.lock();
            shared.queued.push(Arc::clone(&first));
            shared.queued.push(Arc::clone(&aged));
            shared.queued.push(Arc::clone(&young));
        }
        let now = 100 * 1_000_000_000i128;
        host.set_priority_age_ns(30 * 1_000_000_000);
        {
            let shared = host.lock();
            assert_eq!(Some(1), choose_at_locked(&host, &shared, now));
        }
        host.set_priority_age_ns(0);
        {
            let shared = host.lock();
            assert_eq!(Some(0), choose_at_locked(&host, &shared, now));
        }
        host.set_priority_age_ns(50 * 1_000_000_000);
        {
            let shared = host.lock();
            assert_eq!(Some(0), choose_at_locked(&host, &shared, now));
        }
        host.set_priority_age_ns(30 * 1_000_000_000);
        {
            let shared = host.lock();
            // a prefix wait holds the aged background behind the head
            aged.lock().unwrap().prefix = crate::lane_host_prefix::Waiting {
                leader: Some(Arc::clone(&first)),
                ..Default::default()
            };
            assert_eq!(Some(0), choose_at_locked(&host, &shared, now));
            aged.lock().unwrap().prefix = Default::default();
        }
        // a stream runs and the pool admits short prompts only
        let running = host.test_job(4, req(leaked(&[1, 2, 3]), 1, false));
        running.lock().unwrap().seq = 0;
        let live: &'static mut Stream<'static> = Box::leak(Box::new(Stream::init(Spec::new(
            "live",
            leaked(&[1, 2, 3]),
            1,
        ))));
        host.core
            .lock()
            .unwrap()
            .live
            .push(live as *mut Stream<'static>);
        host.lock().admitted.push(Arc::clone(&running));
        host.lock().admissions = 1;
        host.set_admit(|prompt: u32, _: u32| prompt < 64);
        aged.lock().unwrap().request = req(long_prompt, 1, true);
        {
            let shared = host.lock();
            assert_eq!(Some(0), choose_at_locked(&host, &shared, now));
        }
        {
            let mut shared = host.lock();
            shared.queued.clear();
            shared.queued.push(Arc::clone(&aged));
        }
        {
            let shared = host.lock();
            assert_eq!(None, choose_at_locked(&host, &shared, now));
        }
    }

    /// Upstream: `lane_host_admit.zig:221  test "priority aging: a foreground head behind a steady stream of aged backgrounds is admitted within a bound"`.
    #[test]
    fn priority_aging_a_foreground_head_behind_a_steady_stream_of_aged_backgrounds_is_admitted_within_a_bound() {
        let (core, _fake) = core_with(|_| {});
        let host = LaneHost::new(core, Info {
            lanes: 2,
            ..Info::default()
        });
        host.set_priority_age_ns(30 * 1_000_000_000);
        let head = host.test_job(1, req(leaked(&[1, 2, 3]), 1, false));
        head.lock().unwrap().submitted = 100 * 1_000_000_000;
        let mut jobs = Vec::new();
        for i in 0..64i128 {
            let j = host.test_job(
                i as u64 + 2,
                req(leaked(&[4, 5, 6]), 1, true),
            );
            j.lock().unwrap().submitted = if i < 2 {
                (90 + i) * 1_000_000_000
            } else {
                (100 + i) * 1_000_000_000
            };
            jobs.push(j);
        }
        {
            let mut shared = host.lock();
            shared.queued.push(Arc::clone(&head));
            for j in jobs.iter().take(4) {
                shared.queued.push(Arc::clone(j));
            }
        }
        let mut next = 4usize;
        let mut picks = 0usize;
        let admitted = loop {
            if picks >= 32 {
                break 0usize;
            }
            picks += 1;
            let now = (200 + picks as i128) * 1_000_000_000;
            let shared = host.lock();
            let at = choose_at_locked(&host, &shared, now).expect("a pick");
            drop(shared);
            let pick = host.lock().queued[at].clone();
            if Arc::ptr_eq(&pick, &head) {
                break picks;
            }
            let replacement = jobs[next].clone();
            next += 1;
            {
                let mut shared = host.lock();
                let pos = shared
                    .queued
                    .iter()
                    .position(|j| Arc::ptr_eq(j, &pick))
                    .expect("picked queued");
                shared.queued.remove(pos);
                shared.queued.push(replacement);
            }
        };
        assert_eq!(3, admitted);
    }

    /// A pool where prompts of 64 tokens or more fit only when nothing else
    /// runs, and shorter ones always fit.
    fn pool_fits(prompt: u32, _max_tokens: u32) -> bool {
        prompt < 64
    }

    const SHORT_PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
    const LONG_PROMPT: [u32; 64] = [7; 64];

    /// Upstream: `lane_host_admit_test.zig:60  test "a short request behind one that waits for pool room runs beside the running stream"`.
    #[test]
    fn a_short_request_behind_one_that_waits_for_pool_room_runs_beside_the_running_stream() {
        let (core, _fake) = core_with(|_| {});
        let host = LaneHost::new(core, Info {
            lanes: 3,
            ..Info::default()
        })
        .with_admit(pool_fits)
        .start();
        let a = Boxed::new();
        let long = Boxed::new();
        let short = Boxed::new();
        host.submit(
            1,
            req(leaked(&SHORT_PROMPT), 100_000, false),
            Box::new(a.clone_boxed()),
        )
        .unwrap();
        assert!(a.starts_within(2000));
        host.submit(
            2,
            req(leaked(&LONG_PROMPT), 4, false),
            Box::new(long.clone_boxed()),
        )
        .unwrap();
        host.submit(
            3,
            req(leaked(&SHORT_PROMPT), 4, false),
            Box::new(short.clone_boxed()),
        )
        .unwrap();
        assert_eq!(Some(ApiReason::Length), short.wait_for(2000));
        assert_eq!(4, short.state().0);
        assert_eq!(0, long.state().0);
        host.cancel(1);
        assert_eq!(Some(ApiReason::Cancelled), a.wait_for(2000));
        assert_eq!(Some(ApiReason::Length), long.wait_for(2000));
        host.stop();
    }

    /// Upstream: `lane_host_admit_test.zig:92  test "a request that waited for pool room goes next once the streams it waited on end"`.
    #[test]
    fn a_request_that_waited_for_pool_room_goes_next_once_the_streams_it_waited_on_end() {
        let (core, _fake) = core_with(|_| {});
        let host = LaneHost::new(core, Info {
            lanes: 3,
            ..Info::default()
        })
        .with_admit(pool_fits)
        .start();
        let a = Boxed::new();
        let long = Boxed::new();
        let b = Boxed::new();
        let late = Boxed::new();
        host.submit(
            1,
            req(leaked(&SHORT_PROMPT), 100_000, false),
            Box::new(a.clone_boxed()),
        )
        .unwrap();
        assert!(a.starts_within(2000));
        host.submit(
            2,
            req(leaked(&LONG_PROMPT), 4, false),
            Box::new(long.clone_boxed()),
        )
        .unwrap();
        host.submit(
            3,
            req(leaked(&SHORT_PROMPT), 100_000, false),
            Box::new(b.clone_boxed()),
        )
        .unwrap();
        assert!(b.starts_within(2000));
        host.cancel(1);
        assert_eq!(Some(ApiReason::Cancelled), a.wait_for(2000));
        host.submit(
            4,
            req(leaked(&SHORT_PROMPT), 4, false),
            Box::new(late.clone_boxed()),
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(0, late.state().0);
        assert_eq!(0, long.state().0);
        host.cancel(3);
        assert_eq!(Some(ApiReason::Cancelled), b.wait_for(2000));
        assert_eq!(Some(ApiReason::Length), long.wait_for(2000));
        assert_eq!(Some(ApiReason::Length), late.wait_for(2000));
        host.stop();
    }

    /// Upstream: `lane_host_admit_test.zig:130  test "a lane the backend had no memory for is tried again once a lane frees, not given up for good"`.
    #[test]
    fn a_lane_the_backend_had_no_memory_for_is_tried_again_once_a_lane_frees_not_given_up_for_good() {
        let (core, fake) = core_with(|f| {
            f.memory_lanes = Some(1);
        });
        let host = LaneHost::new(core, Info {
            lanes: 2,
            ..Info::default()
        })
        .start();
        let a = Boxed::new();
        let b = Boxed::new();
        host.submit(
            1,
            req(leaked(&SHORT_PROMPT), 100_000, false),
            Box::new(a.clone_boxed()),
        )
        .unwrap();
        assert!(a.starts_within(2000));
        host.submit(
            2,
            req(leaked(&SHORT_PROMPT), 4, false),
            Box::new(b.clone_boxed()),
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(0, b.state().0);
        host.cancel(1);
        assert_eq!(Some(ApiReason::Length), b.wait_for(2000));
        // SAFETY: the leaked fake is the core's backend and outlives the host.
        unsafe {
            (*fake).memory_lanes = None; // the memory is back (the host is idle)
        }
        let c = Boxed::new();
        let d = Boxed::new();
        host.submit(
            3,
            req(leaked(&SHORT_PROMPT), 100_000, false),
            Box::new(c.clone_boxed()),
        )
        .unwrap();
        host.submit(
            4,
            req(leaked(&SHORT_PROMPT), 100_000, false),
            Box::new(d.clone_boxed()),
        )
        .unwrap();
        assert!(c.starts_within(2000));
        assert!(d.starts_within(2000)); // both lanes again
        eprintln!("both");
        host.cancel(3);
        host.cancel(4);
        assert_eq!(Some(ApiReason::Cancelled), c.wait_for(2000));
        eprintln!("cancelled c");
        assert_eq!(Some(ApiReason::Cancelled), d.wait_for(2000));
        eprintln!("cancelled d");
        host.stop();
        eprintln!("stopped");
    }

    /// Upstream: `lane_host_admit_test.zig:167  test "a request the backend has no memory for with nothing else running fails in words instead of spinning"`.
    #[test]
    fn a_request_the_backend_has_no_memory_for_with_nothing_else_running_fails_in_words_instead_of_spinning() {
        let (core, fake) = core_with(|f| {
            f.memory_lanes = Some(0);
        });
        let host = LaneHost::new(core, Info {
            lanes: 2,
            ..Info::default()
        })
        .start();
        let a = Boxed::new();
        host.submit(
            1,
            req(leaked(&SHORT_PROMPT), 4, false),
            Box::new(a.clone_boxed()),
        )
        .unwrap();
        assert_eq!(Some(ApiReason::Failed), a.wait_for(2000));
        assert!(a.0.lock().unwrap().message.contains("memory"));
        // SAFETY: the leaked fake is the core's backend and outlives the host.
        unsafe {
            (*fake).memory_lanes = None;
        }
        let b = Boxed::new();
        host.submit(
            2,
            req(leaked(&SHORT_PROMPT), 4, false),
            Box::new(b.clone_boxed()),
        )
        .unwrap();
        assert_eq!(Some(ApiReason::Length), b.wait_for(2000));
        host.stop();
    }

    /// Upstream: `lane_host_admit.zig:103` `ageFromEnv` parses whole milliseconds,
    /// 0 or anything else keeps foreground-first FIFO.
    #[test]
    fn priority_age_env_parses_whole_milliseconds_and_defaults_to_fifo() {
        let none = |_: &str| None;
        assert_eq!(0, age_from_env_with(&none));
        let set = |name: &str| {
            (name == "TENSORFOLD_PRIORITY_AGE_MS").then(|| " 250\t".to_string())
        };
        assert_eq!(250 * crate::lane_host_prefix::NS_PER_MS, age_from_env_with(&set));
        let bad = |name: &str| (name == "TENSORFOLD_PRIORITY_AGE_MS").then(|| "x".to_string());
        assert_eq!(0, age_from_env_with(&bad));
    }
}
