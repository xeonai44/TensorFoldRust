//! Competing reservations through a lane host: a request whose pages do not fit
//! waits, then runs; nothing stays leased.
//!
//! Port of `zig/src/core/kv_pool_host_test.zig` (259 lines, 7 walks): the
//! four host reserve/admit/cancel walks plus the three counted-pool walks
//! (`:222`, `:227`, `:246`) over the safe `LaneHost::count_pool` /
//! `Ledger::counted` seam and the `PoolHasHost` refusal.
//!
//! Adaptations: `Pages` shares its pool with the fake target's [`Reserve`]
//! seam on the engine thread and publishes its observations through `Arc`
//! atomics for the test/admission predicate; the admission check and event
//! sink are the crate's existing boxed closures/sinks. A counted pool's
//! attachment is inspected through `pool.host_id()`/`pool.ledger_attached()`
//! and `host.kv_ledger_idle()`/`kv_ledger_total()` (upstream reads the raw
//! `pool.host`/`pool.ledger`/`host.kv` fields), and the host identity is the
//! stable `host_token()` instead of `&first.host`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tensorfold_core::kv_pool::{Layout, Lease, Pool};
use tensorfold_engine::{Engine as EngineTrait, Event, EventSink, Id, Info, Reason, Request};
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::engine::Engine as CoreEngine;
use tensorfold_lanes::fake::{Fake, Reserve};
use tensorfold_lanes::lane_host_ledger::PoolHasHost;
use tensorfold_lanes::LaneHost;

const LAYOUT: Layout = Layout {
    fixed_bytes: 0,
    token_bytes: 1,
    page_tokens: 4,
    snap_bytes: 1,
    run_bytes: 0,
    full_layers: 0,
    window: None,
};
const WINDOW: u64 = 1;
const TOKENS: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
const LONG_REPLY: u32 = 100_000; // pages(8 + 100000 + 1) = 25003

#[derive(Default)]
struct Obs {
    available: AtomicUsize,
    most: AtomicUsize,
    leases: AtomicUsize,
    total: AtomicUsize,
    idle: AtomicBool,
}

struct Pages {
    pool: Pool,
    leases: HashMap<usize, Lease>,
    most: usize,
}

impl Pages {
    fn publish(&self, obs: &Obs) {
        obs.available.store(self.pool.available(), Ordering::Relaxed);
        obs.most.store(self.most, Ordering::Relaxed);
        obs.leases.store(self.leases.len(), Ordering::Relaxed);
        obs.total.store(self.pool.total(), Ordering::Relaxed);
        obs.idle.store(self.pool.idle(), Ordering::Release);
    }
}

#[derive(Clone)]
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
    fn new() -> SinkBox {
        SinkBox(Arc::new(Mutex::new(Inner::default())))
    }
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

fn request(prompt: &'static [u32], max_tokens: u32) -> Box<Request<'static>> {
    Box::new(Request { prompt, max_tokens, ..Request::default() })
}

/// Upstream: `kv_pool_host_test.zig:56  const Box`.
fn boxed() -> SinkBox {
    SinkBox::new()
}

/// Upstream: `kv_pool_host_test.zig:99  const Rig`.
struct Rig {
    host: Arc<LaneHost>,
    obs: Arc<Obs>,
}

impl Rig {
    /// Upstream: `kv_pool_host_test.zig:106  fn start`.
    fn start_with(pages: &Rc<RefCell<Pages>>, obs: Arc<Obs>, check: bool, prefill_chunks: usize) -> Rig {
        Rig::try_start_with(pages, obs, check, prefill_chunks, false).unwrap()
    }

    /// Upstream: `kv_pool_host_test.zig:111  fn startWith`.
    fn try_start_with(
        pages: &Rc<RefCell<Pages>>,
        obs: Arc<Obs>,
        check: bool,
        prefill_chunks: usize,
        counted: bool,
    ) -> Result<Rig, PoolHasHost> {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model { exact_width: 8, gpu_tokens: true, hidden_rows: true, ..Model::default() },
                8,
                7,
            )
            .unwrap(),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        if prefill_chunks > 0 {
            fake.prefill_chunks = prefill_chunks;
        }
        let obs_take = Arc::clone(&obs);
        let obs_give = Arc::clone(&obs);
        let pages_take = Rc::clone(pages);
        let pages_give = Rc::clone(pages);
        fake.reserve = Some(Reserve {
            take: Box::new(move |s| {
                // Safety: the engine hands a live stream; reading its prompt
                // shape is the reserve callback's contract (test-only).
                let stream = unsafe { &*s };
                let need = LAYOUT.need(stream.prompt_len as u64, u64::from(stream.max_new), WINDOW);
                let mut p = pages_take.borrow_mut();
                let mut l = Lease::default();
                if p.pool.promise(&mut l, need).is_err() {
                    p.pool.finish(&mut l);
                    p.publish(&obs_take);
                    return Err(tensorfold_lanes::Error::LaneMemory);
                }
                if let Err(_e) = p.pool.cover(&mut l, need, None) {
                    p.pool.finish(&mut l);
                    p.publish(&obs_take);
                    return Err(tensorfold_lanes::Error::LaneMemory);
                }
                p.leases.insert(s as usize, l);
                p.most = p.most.max(p.leases.len());
                p.publish(&obs_take);
                Ok(())
            }),
            give: Box::new(move |s| {
                let mut p = pages_give.borrow_mut();
                if let Some(mut l) = p.leases.remove(&(s as usize)) {
                    p.pool.finish(&mut l);
                }
                p.publish(&obs_give);
            }),
        });
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = CoreEngine::init(cfg, fake, clock);
        let mut host = LaneHost::new(core, Info { lanes: 3, ..Info::default() });
        if check {
            let fits_obs = Arc::clone(&obs);
            host = host.with_admit(move |prompt: u32, max_tokens: u32| {
                LAYOUT.need(u64::from(prompt), u64::from(max_tokens), WINDOW)
                    <= fits_obs.available.load(Ordering::Relaxed)
            });
        }
        if counted {
            let mut p = pages.borrow_mut();
            host.count_pool(&mut p.pool)?;
        }
        let host = host.start();
        Ok(Rig { host, obs })
    }

    fn stop(self) -> Arc<Obs> {
        self.host.stop();
        self.obs
    }
}

/// Upstream: `kv_pool_host_test.zig:133  fn run`.
fn run(check: bool) {
    run_with(check, false);
}

/// Upstream: `kv_pool_host_test.zig:137  fn runWith`.
fn run_with(check: bool, counted: bool) {
    let pages = Rc::new(RefCell::new(Pages {
        pool: Pool::init(25003 + 3, 4),
        leases: HashMap::new(),
        most: 0,
    }));
    let obs = Arc::new(Obs::default());
    let rig = Rig::try_start_with(&pages, Arc::clone(&obs), check, 0, counted).unwrap();
    let e = rig.host.as_ref();
    let a = boxed();
    let b = boxed();
    let c = boxed();
    let running = request(&TOKENS, LONG_REPLY);
    let four = request(&TOKENS, 7); // pages(16) = 4: three are left beside the first
    let two = request(&[3, 1, 4], 4); // pages(8) = 2
    e.submit(1, running, Box::new(a.clone())).unwrap();
    assert!(a.starts_within(2000));
    e.submit(2, four, Box::new(b.clone())).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(0, b.state().0); // it waits for the first stream's pages
    if check {
        e.submit(3, two, Box::new(c.clone())).unwrap();
        assert_eq!(Some(Reason::Length), c.wait_for(2000)); // a request that fits runs beside the first meanwhile
    }
    e.cancel(1);
    assert_eq!(Some(Reason::Cancelled), a.wait_for(2000));
    assert_eq!(Some(Reason::Length), b.wait_for(2000)); // then it runs
    assert_eq!(7, b.state().0);
    let obs = rig.stop();
    {
        let p = pages.borrow();
        assert!(!p.pool.ledger_attached()); // the stopped host's ledger let the pool go
        assert_eq!(if check { 2 } else { 1 }, p.most);
        assert_eq!(0, p.leases.len());
        assert!(p.pool.idle());
        assert_eq!(p.pool.total(), p.pool.nfree);
    }
    assert_eq!(if check { 2 } else { 1 }, obs.most.load(Ordering::Relaxed));
    assert_eq!(0, obs.leases.load(Ordering::Relaxed));
    assert!(obs.idle.load(Ordering::Acquire));
    assert_eq!(obs.total.load(Ordering::Relaxed), 25006);
    assert_eq!(obs.available.load(Ordering::Relaxed), 25006);
}

/// Upstream: `kv_pool_host_test.zig:170  test "a request whose pages do not
/// fit beside a running stream waits for it, then runs; one that fits goes meanwhile"`.
#[test]
fn a_request_whose_pages_do_not_fit_beside_a_running_stream_waits_for_it_then_runs_one_that_fits_goes_meanwhile() {
    run(true);
}

/// Upstream: `kv_pool_host_test.zig:174  test "without an admission check the
/// backend's LaneMemory requeues the request, and it runs once the stream ends"`.
#[test]
fn without_an_admission_check_the_backends_lane_memory_requeues_the_request_and_it_runs_once_the_stream_ends() {
    run(false);
}

/// Upstream: `kv_pool_host_test.zig:178  test "a request past the whole pool
/// with nothing else running fails in words, and the host still serves"`.
#[test]
fn a_request_past_the_whole_pool_with_nothing_else_running_fails_in_words_and_the_host_still_serves() {
    let pages = Rc::new(RefCell::new(Pages { pool: Pool::init(3, 4), leases: HashMap::new(), most: 0 }));
    let obs = Arc::new(Obs::default());
    let rig = Rig::start_with(&pages, Arc::clone(&obs), true, 0);
    let e = rig.host.as_ref();
    let a = boxed();
    let b = boxed();
    let big = request(&TOKENS, 8); // pages(17) = 5
    let small = request(&TOKENS, 3); // pages(12) = 3
    e.submit(1, big, Box::new(a.clone())).unwrap();
    assert_eq!(Some(Reason::Failed), a.wait_for(2000));
    assert!(a.0.lock().unwrap().message.contains("memory"));
    e.submit(2, small, Box::new(b.clone())).unwrap();
    assert_eq!(Some(Reason::Length), b.wait_for(2000));
    let obs = rig.stop();
    assert!(obs.idle.load(Ordering::Acquire));
    assert_eq!(0, obs.leases.load(Ordering::Relaxed));
}

/// Upstream: `kv_pool_host_test.zig:197  test "a cancel during the prompt pass
/// gives the stream's pages back"`.
#[test]
fn a_cancel_during_the_prompt_pass_gives_the_streams_pages_back() {
    let pages = Rc::new(RefCell::new(Pages { pool: Pool::init(8, 4), leases: HashMap::new(), most: 0 }));
    let obs = Arc::new(Obs::default());
    let slot: Arc<Mutex<Option<Arc<LaneHost>>>> = Arc::new(Mutex::new(None));
    let hook_slot = Arc::clone(&slot);
    let rig = {
        // Build the rig manually so the prefill hook can cancel once the host exists.
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model { exact_width: 8, gpu_tokens: true, hidden_rows: true, ..Model::default() },
                8,
                7,
            )
            .unwrap(),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        fake.prefill_chunks = 10;
        fake.prefill_hook = Some(Box::new(move |chunk| {
            if chunk == 2
                && let Some(h) = hook_slot.lock().unwrap().as_ref()
            {
                EngineTrait::cancel(h.as_ref(), 1);
            }
        }));
        let obs_take = Arc::clone(&obs);
        let obs_give = Arc::clone(&obs);
        let pages_take = Rc::clone(&pages);
        let pages_give = Rc::clone(&pages);
        fake.reserve = Some(Reserve {
            take: Box::new(move |s| {
                let stream = unsafe { &*s };
                let need = LAYOUT.need(stream.prompt_len as u64, u64::from(stream.max_new), WINDOW);
                let mut p = pages_take.borrow_mut();
                let mut l = Lease::default();
                if p.pool.promise(&mut l, need).is_err() {
                    p.pool.finish(&mut l);
                    p.publish(&obs_take);
                    return Err(tensorfold_lanes::Error::LaneMemory);
                }
                p.pool.cover(&mut l, need, None).unwrap();
                p.leases.insert(s as usize, l);
                p.most = p.most.max(p.leases.len());
                p.publish(&obs_take);
                Ok(())
            }),
            give: Box::new(move |s| {
                let mut p = pages_give.borrow_mut();
                if let Some(mut l) = p.leases.remove(&(s as usize)) {
                    p.pool.finish(&mut l);
                }
                p.publish(&obs_give);
            }),
        });
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = CoreEngine::init(cfg, fake, clock);
        let host = LaneHost::new(core, Info { lanes: 3, ..Info::default() })
            .with_admit({
                let fits_obs = Arc::clone(&obs);
                move |prompt: u32, max_tokens: u32| {
                    LAYOUT.need(u64::from(prompt), u64::from(max_tokens), WINDOW)
                        <= fits_obs.available.load(Ordering::Relaxed)
                }
            })
            .start();
        *slot.lock().unwrap() = Some(Arc::clone(&host));
        Rig { host, obs: Arc::clone(&obs) }
    };
    let e = rig.host.as_ref();
    let a = boxed();
    let r = request(&TOKENS, 4);
    e.submit(1, r, Box::new(a.clone())).unwrap();
    assert_eq!(Some(Reason::Cancelled), a.wait_for(2000));
    let obs = rig.stop();
    assert_eq!(1, obs.most.load(Ordering::Relaxed));
    assert!(obs.idle.load(Ordering::Acquire));
    assert_eq!(0, obs.leases.load(Ordering::Relaxed));
}

/// Upstream: `kv_pool_host_test.zig:222  test "a pool counted in the host's
/// ledger admits as it did alone: the same waits, the same streams at once,
/// idle"`.
#[test]
fn a_pool_counted_in_the_hosts_ledger_admits_as_it_did_alone_the_same_waits_the_same_streams_at_once_idle()
{
    run_with(true, true);
    run_with(false, true);
}

/// Upstream: `kv_pool_host_test.zig:227  test "a counted pool: a request past
/// it with nothing else running fails in words, and the host still serves"`.
#[test]
fn a_counted_pool_a_request_past_it_with_nothing_else_running_fails_in_words_and_the_host_still_serves() {
    let pages = Rc::new(RefCell::new(Pages { pool: Pool::init(3, 4), leases: HashMap::new(), most: 0 }));
    let obs = Arc::new(Obs::default());
    let rig = Rig::try_start_with(&pages, obs, true, 0, true).unwrap();
    assert!(rig.host.kv_ledger_idle());
    assert_eq!(rig.host.kv_ledger_total(), Some(3 * 4));
    let e = rig.host.as_ref();
    let a = boxed();
    let b = boxed();
    let big = request(&TOKENS, 8); // pages(17) = 5
    let small = request(&TOKENS, 3); // pages(12) = 3
    e.submit(1, big, Box::new(a.clone())).unwrap();
    assert_eq!(Some(Reason::Failed), a.wait_for(2000));
    e.submit(2, small, Box::new(b.clone())).unwrap();
    assert_eq!(Some(Reason::Length), b.wait_for(2000));
    rig.stop();
    let p = pages.borrow();
    assert!(p.pool.idle());
    assert!(!p.pool.ledger_attached());
}

/// Upstream: `kv_pool_host_test.zig:246  test "one host counts a pool: a
/// second is refused while the first holds it, and counts it once the first
/// stops"`.
#[test]
fn one_host_counts_a_pool_a_second_is_refused_while_the_first_holds_it_and_counts_it_once_the_first_stops()
{
    let pages = Rc::new(RefCell::new(Pages { pool: Pool::init(3, 4), leases: HashMap::new(), most: 0 }));
    let first = Rig::try_start_with(&pages, Arc::new(Obs::default()), true, 0, true).unwrap();
    let first_token = first.host.host_token();
    assert_eq!(pages.borrow().pool.host_id(), Some(first_token));
    let second = Rig::try_start_with(&pages, Arc::new(Obs::default()), true, 0, true);
    assert_eq!(second.err(), Some(PoolHasHost));
    assert_eq!(pages.borrow().pool.host_id(), Some(first_token));
    first.stop();
    {
        let p = pages.borrow();
        assert_eq!(p.pool.host_id(), None);
        assert!(!p.pool.ledger_attached());
    }
    let second = Rig::try_start_with(&pages, Arc::new(Obs::default()), true, 0, true).unwrap();
    let second_token = second.host.host_token();
    assert_ne!(second_token, first_token);
    assert_eq!(pages.borrow().pool.host_id(), Some(second_token));
    second.stop();
    let p = pages.borrow();
    assert_eq!(p.pool.host_id(), None);
    assert!(!p.pool.ledger_attached());
}
