//! The lane host under memory pressure: admission held to one stream, no new
//! kept states, the cache shed, 503s.
//!
//! Port of `zig/src/core/lane_host_pressure.zig` (37 lines). The governor and
//! cache shedding are already ported (`tensorfold_core::memory_pressure` and
//! `prompt_cache_shed`); this module wires them into the lane host's round
//! loop, admission and submission.

use crate::lane_host::LaneHost;
use tensorfold_core::memory_pressure::Level;

/// On the engine thread once a loop: a reading at most every `every_ns`, a
/// change logged once, the cache acted on.
///
/// Upstream: `lane_host_pressure.zig:6  pub fn step`.
pub fn step(h: &LaneHost) {
    step_at(h, crate::rows_io::now_ns());
}

/// `step` with the engine thread's reading time (for deterministic walks).
pub fn step_at(h: &LaneHost, now: i128) {
    let Some(polled) = poll(h, now) else {
        return;
    };
    let Some(store) = polled.store else {
        return;
    };
    let mut s = store.lock().unwrap_or_else(|e| e.into_inner());
    let hold = polled.level != Level::Normal;
    s.set_hold(hold);
    if hold {
        let _ = s.shed(polled.mark.unwrap_or(0));
    }
    let percent = u64::from(polled.percent);
    let mark = |budget: u64| budget / 100 * percent + budget % 100 * percent / 100;
    s.scopes_pressure(hold, &mark);
}

/// The governor's poll result and the cache it acts on.
struct Polled {
    level: Level,
    percent: u8,
    mark: Option<u64>,
    store: Option<
        std::sync::Arc<std::sync::Mutex<Box<dyn crate::prompt_cache::CacheStore>>>,
    >,
}

/// Poll the governor once and compute the cache's mark; the governor's change
/// line is logged once. Returns the cache handle when the host has one.
fn poll(h: &LaneHost, now: i128) -> Option<Polled> {
    let mut guard = h.pressure.lock().unwrap_or_else(|e| e.into_inner());
    let g = guard.as_mut()?;
    let change = g.poll(now);
    let level = g.level;
    let percent = g.percent;
    let store = h.cache_handle().cloned();
    let mark = store
        .as_ref()
        .map(|s| g.mark(s.lock().unwrap_or_else(|e| e.into_inner()).budget_bytes()));
    if let Some(c) = change {
        g.log.write(c, mark);
    }
    Some(Polled {
        level,
        percent,
        mark,
        store,
    })
}

/// Whether a new request is refused: the governed level is critical (lock held).
///
/// Upstream: `lane_host_pressure.zig:26  pub fn refuses`.
pub fn refuses(h: &LaneHost) -> bool {
    h.pressure_level() == Some(Level::Critical)
}

/// Whether admission holds: under pressure a stream already runs, so no other
/// starts beside it (lock held).
///
/// Upstream: `lane_host_pressure.zig:32  pub fn holds`.
pub fn holds(h: &LaneHost) -> bool {
    holds_level(h.pressure_level(), h.lock().admitted.len())
}

/// Pure form of `holds` for a caller that already holds the host's lock.
pub fn holds_level(level: Option<Level>, admitted: usize) -> bool {
    matches!(level, Some(l) if l != Level::Normal) && admitted > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane_host::LaneHost;
    use crate::prompt_cache::{CacheStore, Lookup, Rules, Saved, Snapshots, Store, StoreError};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU8, Ordering};
    use tensorfold_core::memory_pressure::{Change, Governor, Source};

    /// A `Send` family over the cache test: its state is an owned byte box.
    #[derive(Clone)]
    struct TinySnaps;

    impl Snapshots for TinySnaps {
        fn bytes(&self, _at: u32) -> u64 {
            512
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Ok(Box::new(0u8))
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Err(StoreError::CopyFailed)
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }

    /// The shared handle of the test's `Store<TinySnaps>` behind `LaneHost`'s
    /// type-erased cache.
    struct SharedTiny(Arc<std::sync::Mutex<Store<TinySnaps>>>);

    impl CacheStore for SharedTiny {
        fn lookup_rewind(
            &mut self,
            prompt: &[u32],
            history_len: u32,
            rewind_len: u32,
            shared: &[u32],
            starts: &[u32],
        ) -> Lookup {
            self.0
                .lock()
                .unwrap()
                .lookup_rewind(prompt, history_len, rewind_len, shared, starts, &[])
        }
        fn keep(
            &mut self,
            prompt: &[u32],
            at: u32,
            owner: *mut core::ffi::c_void,
            starts: &[u32],
        ) -> bool {
            self.0.lock().unwrap().keep(prompt, at, owner, starts, &[])
        }
        fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
            self.0.lock().unwrap().resumed(id, prompt, ok);
        }
        fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
            let mut g = self.0.lock().unwrap();
            CacheStore::saved_ptr(&mut *g, id)
        }
        fn entry_at(&self, id: u64) -> u32 {
            self.0.lock().unwrap().entry_at(id)
        }
        fn clear(&mut self) {
            self.0.lock().unwrap().clear();
        }
        fn counts_kept(&self) -> u64 {
            self.0.lock().unwrap().counts.kept
        }
        fn set_hold(&mut self, hold: bool) {
            self.0.lock().unwrap().hold = hold;
        }
        fn shed(&mut self, mark: u64) -> bool {
            crate::prompt_cache_shed::shed(&mut self.0.lock().unwrap(), mark)
        }
        fn budget_bytes(&self) -> u64 {
            self.0.lock().unwrap().budget
        }
    }

    fn core_for_test() -> crate::engine::Engine<'static> {
        let cfg: &'static crate::config::Config = Box::leak(Box::new(
            crate::config::Config::new(&crate::config::Model::default(), 1, 0)
                .expect("the test config"),
        ));
        let fake: &'static mut crate::fake::Fake =
            Box::leak(Box::new(crate::fake::Fake::new()));
        let clock: &'static mut crate::backend::FixedClock =
            Box::leak(Box::new(crate::backend::FixedClock::default()));
        crate::engine::Engine::init(cfg, fake, clock)
    }

    /// Upstream: `lane_host_pressure_test.zig:316  test "memory pressure: a
    /// populated scoped store shares the budget and sheds under warning"` —
    /// adapted to the port's single shared store (handover scopes are not
    /// ported).
    #[test]
    fn warning_holds_the_store_and_sheds_it_to_the_watermark() {
        let store = Arc::new(std::sync::Mutex::new(Store::new(
            TinySnaps,
            Rules {
                min_prompt: 0,
                min_gap: 1,
                ..Rules::default()
            },
            1000,
        )));
        let host = LaneHost::new(core_for_test(), tensorfold_engine::Info::default())
            .with_cache(Box::new(SharedTiny(store.clone())));
        {
            let mut s = store.lock().unwrap();
            assert!(s.keep(
                &[11, 12, 13, 14, 15, 16, 17, 18],
                4,
                std::ptr::null_mut(),
                &[],
                &[]
            ));
            assert_eq!(1, s.entries().len());
        }
        let level = Arc::new(AtomicU8::new(Level::Warning as u8));
        let l = level.clone();
        let gov = Governor {
            source: Source::from_fn(move || Some(match l.load(Ordering::Acquire) {
                0 => Level::Normal,
                1 => Level::Warning,
                _ => Level::Critical,
            })),
            percent: 50,
            every_ns: 0,
            calm_ns: 0,
            ..Governor::default()
        };
        host.set_pressure(Some(gov));
        step_at(&host, 0);
        let s = store.lock().unwrap();
        assert!(s.hold);
        assert_eq!(0, s.entries().len());
        assert_eq!(1, s.counts.evicted);
        drop(s);
        level.store(Level::Normal as u8, Ordering::Release);
        step_at(&host, 1);
        assert!(!store.lock().unwrap().hold);
    }

    /// Upstream: `lane_host_pressure_test.zig:246`'s level transitions and
    /// `lane_host_pressure.zig:26`/`:32` — refuses at critical, holds admission
    /// to one stream under warning/critical, logs each change once.
    #[test]
    fn warning_holds_refuses_and_releases_admission_by_level() {
        let host = LaneHost::test_host(2);
        let level = Arc::new(AtomicU8::new(Level::Normal as u8));
        let l = level.clone();
        let mut gov = Governor {
            source: Source::from_fn(move || Some(match l.load(Ordering::Acquire) {
                0 => Level::Normal,
                1 => Level::Warning,
                _ => Level::Critical,
            })),
            every_ns: 0,
            calm_ns: 0,
            ..Governor::default()
        };
        gov.percent = 50;
        host.set_pressure(Some(gov));
        let changes = Arc::new(std::sync::Mutex::new(Vec::<Change>::new()));
        let heard = changes.clone();
        {
            let mut g = host.pressure.lock().unwrap();
            g.as_mut().unwrap().log =
                tensorfold_core::memory_pressure::Log::record(move |c, _| {
                    heard.lock().unwrap().push(c);
                });
        }
        assert!(!refuses(&host));
        assert!(!holds(&host));
        assert!(!holds_level(Some(Level::Warning), 0));
        assert!(holds_level(Some(Level::Critical), 1));
        let job = host.test_job(1, Box::new(tensorfold_engine::Request::default()));
        host.test_push_admitted(&job);
        assert!(!holds(&host));
        level.store(Level::Warning as u8, Ordering::Release);
        step_at(&host, 0);
        assert_eq!(host.pressure_level(), Some(Level::Warning));
        assert!(holds(&host));
        assert!(!refuses(&host));
        level.store(Level::Critical as u8, Ordering::Release);
        step_at(&host, 1);
        assert!(refuses(&host));
        level.store(Level::Normal as u8, Ordering::Release);
        step_at(&host, 2);
        assert_eq!(host.pressure_level(), Some(Level::Normal));
        assert!(!holds(&host));
        assert!(!refuses(&host));
        let seen = changes.lock().unwrap().clone();
        assert_eq!(
            seen,
            [
                Change {
                    from: Level::Normal,
                    to: Level::Warning
                },
                Change {
                    from: Level::Warning,
                    to: Level::Critical
                },
                Change {
                    from: Level::Critical,
                    to: Level::Normal
                }
            ]
        );
    }

    /// A live host under a pressure dial: warning holds admission to one
    /// stream, critical refuses new requests with MemoryPressure, normal
    /// resumes the queued request beside the running one.
    ///
    /// Upstream: `lane_host_pressure_test.zig:246` and `:294` (adapted: no
    /// cache scopes or workload equivalence here; the port's single shared
    /// store walk above covers shedding).
    #[test]
    fn warning_holds_admission_critical_refuses_and_normal_resumes_live() {
        use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request, SubmitError};
        use std::sync::Mutex;

        #[derive(Clone, Default)]
        struct Reply(Arc<Mutex<(Vec<u32>, Option<Reason>)>>);
        impl EventSink for Reply {
            fn event(&mut self, _id: Id, e: Event<'_>) {
                let mut g = self.0.lock().unwrap();
                match e {
                    Event::Tokens(t) => g.0.extend_from_slice(t),
                    Event::Finished(f) => g.1 = Some(f.reason),
                    _ => {}
                }
            }
        }
        impl Reply {
            fn count(&self) -> usize {
                self.0.lock().unwrap().0.len()
            }
            fn done(&self) -> Option<Reason> {
                self.0.lock().unwrap().1
            }
            fn wait(&self) -> Reason {
                let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
                loop {
                    if let Some(r) = self.done() {
                        return r;
                    }
                    assert!(std::time::Instant::now() < until, "RequestTimedOut");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
        fn wait_level(h: &LaneHost, want: Level) {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                if h.pressure_level() == Some(want) {
                    return;
                }
                assert!(std::time::Instant::now() < until, "LevelNotReached");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let level = Arc::new(AtomicU8::new(Level::Normal as u8));
        let l = level.clone();
        let mut gov = Governor {
            source: Source::from_fn(move || Some(match l.load(Ordering::Acquire) {
                0 => Level::Normal,
                1 => Level::Warning,
                _ => Level::Critical,
            })),
            percent: 50,
            every_ns: 0,
            calm_ns: 0,
            ..Governor::default()
        };
        gov.log = tensorfold_core::memory_pressure::Log::record(|_, _| {});
        let core = core_for_test();
        let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
            .with_pressure(gov)
            .start();
        let short = [8u32, 6, 7, 5, 3, 0, 9];
        let t2 = [2u32, 7, 1, 8, 2, 8, 1, 8, 2, 8];
        let sp: &'static [u32] = Box::leak(short.to_vec().into_boxed_slice());
        let t2s: &'static [u32] = Box::leak(t2.to_vec().into_boxed_slice());
        let running = Reply::default();
        host.submit(
            1,
            Box::new(Request {
                prompt: sp,
                max_tokens: 100_000,
                ..Request::default()
            }),
            Box::new(running.clone()),
        )
        .unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while running.count() == 0 {
            assert!(std::time::Instant::now() < until, "NoFirstToken");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        level.store(Level::Warning as u8, Ordering::Release);
        wait_level(&host, Level::Warning);
        let held = Reply::default();
        host.submit(
            2,
            Box::new(Request {
                prompt: t2s,
                max_tokens: 6,
                ..Request::default()
            }),
            Box::new(held.clone()),
        )
        .unwrap(); // queued, not refused
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(0, held.count()); // no second stream beside the running one
        level.store(Level::Critical as u8, Ordering::Release);
        wait_level(&host, Level::Critical);
        let refused = Reply::default();
        assert_eq!(
            Err(SubmitError::MemoryPressure),
            host.submit(
                3,
                Box::new(Request {
                    prompt: t2s,
                    max_tokens: 6,
                    ..Request::default()
                }),
                Box::new(refused.clone()),
            )
        );
        assert!(refused.done().is_none());
        level.store(Level::Normal as u8, Ordering::Release);
        wait_level(&host, Level::Normal);
        assert_eq!(Reason::Length, held.wait()); // admitted again beside the running stream
        assert_eq!(6, held.count());
        let mut history = t2.to_vec();
        let mut want = Vec::new();
        while want.len() < 6 {
            let token = crate::fake::next(&history, None, history.len() as u64);
            history.push(token);
            want.push(token);
        }
        assert_eq!(want, held.0.lock().unwrap().0);
        host.cancel(1);
        assert_eq!(Reason::Cancelled, running.wait());
        host.stop();
    }
}
