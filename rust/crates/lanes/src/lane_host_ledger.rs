//! The lane host's KV ledger: a job promises its caches' bytes as it leaves
//! the queue and returns them as it ends.
//!
//! Port of `zig/src/core/lane_host_ledger.zig` (102 lines). The byte budget
//! itself is the ported `tensorfold_core::kv_ledger`; this module adapts the
//! host's per-job leases and admission hooks to it, and counts a paged pool
//! through `count`/`uncount` (safe shared pool link instead of upstream's raw
//! `*Pool`/gate pointers).

use crate::lane_host::{Job, LaneHost};
use tensorfold_core::kv_ledger::{CountedPool, Ledger, Standing};
use tensorfold_core::kv_pool::Pool;

/// A pool another host already counts (upstream `error.PoolHasHost`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolHasHost;

impl std::fmt::Display for PoolHasHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PoolHasHost")
    }
}

impl std::error::Error for PoolHasHost {}

/// A job's caches exceed the whole budget alone.
///
/// Upstream: `lane_host_ledger.zig:101  pub const too_big`.
pub const TOO_BIG: &str = "this request's caches exceed the whole KV budget with nothing else running: lower max_tokens or --context";

/// A memory prefix does not fit the remaining prompt budget.
///
/// Upstream: `lane_host_ledger.zig:65  pub const memory_unfit`.
pub const MEMORY_UNFIT: &str = "the memory prefix this request would run does not fit the memory left for prompts";

/// The ledger a priced lane host holds: the byte budget, the family's cache
/// cost, and the optional standing streams paid at load.
///
/// Upstream: `engine_admission.zig:6  pub const Ledger` + `lane_host.zig:96
/// kv: ?kv.Ledger`.
pub struct ByteLedger {
    pub ledger: Ledger,
    pub cost: Box<dyn Fn(u32, u32) -> u64 + Send + Sync>,
    /// Whether jobs promise bytes as they leave the queue (`Info.ledger`);
    /// a counted pool promises its own pages instead.
    priced: bool,
}

impl ByteLedger {
    /// A byte budget whose family prices a `(prompt_len, max_tokens)` request.
    pub fn new(
        total: u64,
        cost: impl Fn(u32, u32) -> u64 + Send + Sync + 'static,
    ) -> ByteLedger {
        ByteLedger {
            ledger: Ledger::new(total),
            cost: Box::new(cost),
            priced: true,
        }
    }

    /// Standing streams paid at load inside the same total.
    pub fn with_standing(mut self, standing: Standing) -> ByteLedger {
        self.ledger.set_standing(standing);
        self
    }

    /// A ledger over a paged pool's counts (the pool's pages are the budget);
    /// the pool's promises pass this ledger alone, never a job-byte price.
    pub fn from_pages(
        pool: Box<dyn CountedPool>,
        cost: impl Fn(u32, u32) -> u64 + Send + Sync + 'static,
    ) -> ByteLedger {
        ByteLedger {
            ledger: Ledger::of_pages(pool),
            cost: Box::new(cost),
            priced: false,
        }
    }

    /// A ledger counting `pool`'s pages and gate on this host (upstream
    /// `lane_host_ledger.count` after `ofPages`).
    pub fn counted(pool: &mut Pool, host: Option<usize>) -> ByteLedger {
        ByteLedger {
            ledger: Ledger::counted(pool, host),
            cost: Box::new(|_, _| 0),
            priced: false,
        }
    }
}

/// Whether jobs promise bytes as they leave the queue; a paged family's pool
/// promises its own.
///
/// Upstream: `lane_host_ledger.zig:14  pub fn priced`.
pub fn priced(h: &LaneHost) -> bool {
    h.kv.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|hl| hl.priced)
}

/// `pool`'s pages count in this host's ledger, which alone admits them; a
/// pool another host counts is refused.
///
/// Upstream: `lane_host_ledger.zig:19  pub fn count`.
pub fn count(h: &mut LaneHost, pool: &mut Pool) -> Result<(), PoolHasHost> {
    if pool.host_id().is_some() {
        return Err(PoolHasHost);
    }
    {
        let guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(guard.is_none() && !pool.ledger_attached());
    }
    let ledger = ByteLedger::counted(pool, Some(h.host_token));
    *h.kv.lock().unwrap_or_else(|e| e.into_inner()) = Some(ledger);
    Ok(())
}

fn cost_of(hl: &ByteLedger, job: &Job) -> u64 {
    (hl.cost)(job.request.prompt.len() as u32, job.request.max_tokens)
}

/// What `job`'s caches cost at most (the family's price for its prompt and
/// reply).
pub fn cost(h: &LaneHost, job: &Job) -> u64 {
    let guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .filter(|hl| hl.priced)
        .map_or(0, |hl| cost_of(hl, job))
}

/// Whether `job` fits beside what admitted jobs hold now; the caller holds the
/// lock.
///
/// Upstream: `lane_host_ledger.zig:62  pub fn fits`.
pub fn fits(h: &LaneHost, job: &Job) -> bool {
    let guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hl) = guard.as_ref() else {
        return true;
    };
    if !hl.priced {
        return true;
    }
    let bytes = cost_of(hl, job);
    hl.ledger.fits(bytes)
}

/// Promise `job`'s bytes as it leaves the queue (true without a priced ledger);
/// false: they do not fit now.
///
/// Upstream: `lane_host_ledger.zig:67  pub fn promise`.
pub fn promise(h: &LaneHost, job: &mut Job) -> bool {
    let mut guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hl) = guard.as_mut() else {
        return true;
    };
    if !hl.priced {
        return true;
    }
    let bytes = cost_of(hl, job);
    hl.ledger.promise(&mut job.lease, bytes).is_ok()
}

/// `job`'s promise raised to a prompt of `prompt_len` rows, as its memory
/// prefix makes it; false: it does not fit.
///
/// Upstream: `lane_host_ledger.zig:71  pub fn grow`.
pub fn grow(h: &LaneHost, job: &mut Job, prompt_len: usize) -> bool {
    let mut guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hl) = guard.as_mut() else {
        return true;
    };
    if !hl.priced {
        return true;
    }
    let Ok(prompt_len) = u32::try_from(prompt_len) else {
        return false;
    };
    let bytes = (hl.cost)(prompt_len, job.request.max_tokens);
    hl.ledger.grow(&mut job.lease, bytes).is_ok()
}

/// `job`'s bytes go back (nothing without a ledger or a lease); the caller
/// holds the lock.
///
/// Upstream: `lane_host_ledger.zig:83  pub fn release`.
pub fn release(h: &LaneHost, job: &mut Job) {
    let mut guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hl) = guard.as_mut() {
        hl.ledger.finish(&mut job.lease);
    }
}

/// Whether any admitted job holds bytes now.
///
/// Upstream: `lane_host_ledger.zig:88  pub fn outstanding`.
pub fn outstanding(h: &LaneHost) -> bool {
    let guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|hl| !hl.ledger.idle())
}

/// Whether `job` alone exceeds the whole budget: with nothing else promised it
/// would wait forever.
///
/// Upstream: `lane_host_ledger.zig:93  pub fn never`.
pub fn never(h: &LaneHost, job: &Job) -> bool {
    let guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hl) = guard.as_ref() else {
        return false;
    };
    if !hl.priced {
        return false;
    }
    let bytes = cost_of(hl, job);
    hl.ledger.idle() && !hl.ledger.fits(bytes)
}

/// At stop every job has ended: bytes still promised mean a lease that never
/// came back.
///
/// Upstream: `lane_host_ledger.zig:97  pub fn checkIdle`.
pub fn check_idle(h: &LaneHost) {
    let guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hl) = guard.as_ref() else {
        return;
    };
    if hl.ledger.promised > 0 {
        eprintln!(
            "kv ledger: {} of {} bytes still promised at stop",
            hl.ledger.promised, hl.ledger.total
        );
    }
    if hl.ledger.bound > 0 {
        eprintln!(
            "kv ledger: {} standing streams still held at stop",
            hl.ledger.bound
        );
    }
}

/// The pool stops counting in this host's ledger and admits on its own pages
/// again (the host is stopping).
///
/// Upstream: `lane_host_ledger.zig:48  pub fn uncount`.
pub fn uncount(h: &LaneHost) {
    let mut guard = h.kv.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hl) = guard.as_mut() {
        hl.ledger.detach();
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};
    use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

    const EIGHT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
    const THREE: [u32; 3] = [2, 7, 1];

    #[derive(Clone, Default)]
    struct SinkBox(Arc<Mutex<Inner>>);

    #[derive(Default)]
    struct Inner {
        tokens: usize,
        done: Option<Reason>,
        message: String,
    }

    impl EventSink for SinkBox {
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

    impl SinkBox {
        fn state(&self) -> (usize, Option<Reason>) {
            let g = self.0.lock().unwrap();
            (g.tokens, g.done)
        }
        fn wait_for(&self, ms: usize) -> Option<Reason> {
            for _ in 0..ms {
                if let (_, Some(r)) = self.state() {
                    return Some(r);
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            self.state().1
        }
        fn starts_within(&self, ms: usize) -> bool {
            for _ in 0..ms {
                if self.state().0 > 0 {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            self.state().0 > 0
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

    struct Rig {
        host: Arc<LaneHost>,
        last_max: Arc<AtomicU32>,
    }

    impl Rig {
        fn new(total: u64) -> Rig {
            let last_max = Arc::new(AtomicU32::new(0));
            let m = last_max.clone();
            let host = LaneHost::new(core_for_test(), Info {
                lanes: 4,
                ..Info::default()
            })
            .with_ledger(total, move |prompt, max_tokens| {
                m.store(max_tokens, Ordering::Relaxed);
                u64::from(prompt)
            })
            .start();
            Rig { host, last_max }
        }
        fn promised(&self) -> u64 {
            let g = self.host.kv.lock().unwrap();
            g.as_ref().map_or(0, |hl| hl.ledger.promised)
        }
        fn idle(&self) -> bool {
            let g = self.host.kv.lock().unwrap();
            g.as_ref().is_none_or(|hl| hl.ledger.idle())
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            self.host.stop();
        }
    }

    fn request(prompt: &'static [u32], max_tokens: u32) -> Box<Request<'static>> {
        Box::new(Request {
            prompt,
            max_tokens,
            ..Request::default()
        })
    }

    /// Upstream: `lane_host_ledger_test.zig:92  test "ledger: requests past the
    /// budget wait for bytes, then run as leases come back"`.
    #[test]
    fn requests_past_the_budget_wait_for_bytes_then_run_as_leases_come_back() {
        let rig = Rig::new(16);
        let e = rig.host.as_ref();
        let running = || request(&EIGHT, 100_000);
        let boxes: Vec<SinkBox> = (0..3).map(|_| SinkBox::default()).collect();
        e.submit(1, running(), Box::new(boxes[0].clone())).unwrap();
        e.submit(2, running(), Box::new(boxes[1].clone())).unwrap();
        assert!(boxes[0].starts_within(2000) && boxes[1].starts_within(2000));
        e.submit(3, running(), Box::new(boxes[2].clone())).unwrap(); // 8 more bytes than the 16 the ledger holds
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!((0, None), boxes[2].state());
        assert_eq!(16, rig.promised());
        e.cancel(1);
        assert_eq!(Some(Reason::Cancelled), boxes[0].wait_for(2000));
        assert!(boxes[2].starts_within(2000)); // its bytes came back
        assert_eq!(100_000, rig.last_max.load(Ordering::Relaxed)); // the cost hears the reply limit
        e.cancel(2);
        e.cancel(3);
        assert_eq!(Some(Reason::Cancelled), boxes[2].wait_for(2000));
        rig.host.stop();
        assert!(rig.idle());
    }

    /// Upstream: `lane_host_ledger_test.zig:161  test "ledger: a request past
    /// the whole budget fails in words instead of waiting forever"`.
    #[test]
    fn a_request_past_the_whole_budget_fails_in_words_instead_of_waiting_forever() {
        let rig = Rig::new(4);
        let e = rig.host.as_ref();
        let a = SinkBox::default();
        let b = SinkBox::default();
        e.submit(1, request(&EIGHT, 4), Box::new(a.clone())).unwrap();
        assert_eq!(Some(Reason::Failed), a.wait_for(2000));
        assert!(
            a.0.lock().unwrap().message.contains("KV budget"),
            "{}",
            a.0.lock().unwrap().message
        );
        e.submit(2, request(&THREE, 4), Box::new(b.clone())).unwrap();
        assert_eq!(Some(Reason::Length), b.wait_for(2000)); // the host still serves
        rig.host.stop();
        assert!(rig.idle());
    }

    /// Upstream: `lane_host_ledger_test.zig:212  test "ledger: cancelled while
    /// queued or running, every lease comes back"`.
    #[test]
    fn cancelled_while_queued_or_running_every_lease_comes_back() {
        let rig = Rig::new(8);
        let e = rig.host.as_ref();
        let a = SinkBox::default();
        let b = SinkBox::default();
        e.submit(1, request(&EIGHT, 100_000), Box::new(a.clone())).unwrap();
        assert!(a.starts_within(2000));
        e.submit(2, request(&EIGHT, 100_000), Box::new(b.clone())).unwrap();
        e.cancel(2); // still queued: it never promised
        assert_eq!(Some(Reason::Cancelled), b.wait_for(2000));
        e.cancel(1);
        assert_eq!(Some(Reason::Cancelled), a.wait_for(2000));
        assert_eq!(0, rig.promised());
        rig.host.stop();
        assert!(rig.idle());
    }

    /// Upstream's `rounds = .{ .ctx = &c, .vtable = undefined }` is never called:
    /// `start` refuses first. A marker planner keeps the vtable undefined in
    /// spirit while satisfying the safe trait.
    struct NoPlanner;

    impl crate::lane_rounds::Planner for NoPlanner {
        fn begin_admit(&mut self) {
            unreachable!("a refused start never runs its planner");
        }
        fn admit(
            &mut self,
            _ask: crate::lane_rounds::Ask<'_>,
        ) -> (crate::lane_rounds::Verdict, String) {
            unreachable!("a refused start never runs its planner");
        }
        fn admitted(&mut self) -> Result<(), String> {
            unreachable!("a refused start never runs its planner");
        }
        fn arm(&mut self, _key: usize) {
            unreachable!("a refused start never runs its planner");
        }
        fn began(&mut self, _key: usize, _damaged: bool) {
            unreachable!("a refused start never runs its planner");
        }
        fn plan(
            &mut self,
            _pieces: &mut Vec<crate::lane_rounds::Piece>,
            _finals: &mut Vec<usize>,
        ) -> Result<(), String> {
            unreachable!("a refused start never runs its planner");
        }
        fn left(&mut self, _key: usize) {
            unreachable!("a refused start never runs its planner");
        }
        fn after(&mut self, _piece_s: f64, _decode_s: f64) {
            unreachable!("a refused start never runs its planner");
        }
    }

    /// Upstream: `lane_host_ledger_test.zig:272  test "ledger: a round
    /// planner, which admits past takeJob's promise, is refused at start"`.
    ///
    /// Labelled adaptation: upstream sets `host.rounds = .{ .ctx = &c,
    /// .vtable = undefined }`; Rust installs a marker `Planner` whose callbacks
    /// are never reached because `try_start` refuses before spawning the
    /// engine thread.
    #[test]
    fn a_round_planner_is_refused_at_start() {
        let host = LaneHost::new(
            core_for_test(),
            Info {
                lanes: 2,
                ..Info::default()
            },
        )
        .with_ledger(16, |prompt, _| u64::from(prompt))
        .with_rounds(Box::new(NoPlanner));
        assert!(matches!(host.try_start(), Err("LedgerWithRounds")));
    }
}
