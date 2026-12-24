//! The server's load ledger: scheduler load a host publishes as it happens,
//! read whole by `/metrics` and `/v1/load`.
//!
//! Port of `zig/src/core/load_ledger.zig` (251 lines). Zig's raw
//! `*Ledger` + `*Engine` handles become an `Arc<Shared>` ledger with an epoch
//! (so a stale producer is safe to call and writes nothing) and an
//! `Arc<dyn LoadHost>` attachment. `LoadHost` is the safe seam for upstream's
//! optional `Engine.load` vtable slot (`engine_api.zig:335`): a host reports
//! its `info().lanes` and receives the producer at attach / `None` at detach.
//! The fixed reason arrays come from core's `wait_reason` port, re-exported
//! as [`reasons`] like upstream (`load_ledger.zig:5`).

use std::sync::{Arc, Mutex, MutexGuard};
use tensorfold_engine::Info;

/// The fixed wait, refusal and failure reasons the ledger counts by
/// (`wait_reason.zig`).
pub use tensorfold_core::wait_reason as reasons;

use reasons::{Failure, Refusal};

/// The model routes `http_requests_active` counts apart; a fixed set, so the
/// label never grows.
///
/// Upstream: `load_ledger.zig:8  pub const RouteGroup = enum { ... }`;
/// `other` stays last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum RouteGroup {
    ChatCompletions,
    Completions,
    Responses,
    Messages,
    Embeddings,
    Speech,
    Other,
}

/// Upstream: `load_ledger.zig:9  const groups = @backingInt(RouteGroup.other) + 1`.
pub const GROUPS: usize = RouteGroup::Other as usize + 1;

/// Every route group in enum order (`std.enums.values(RouteGroup)`).
pub const ROUTE_GROUPS: [RouteGroup; GROUPS] = [
    RouteGroup::ChatCompletions,
    RouteGroup::Completions,
    RouteGroup::Responses,
    RouteGroup::Messages,
    RouteGroup::Embeddings,
    RouteGroup::Speech,
    RouteGroup::Other,
];

/// How an engine holds its KV state: a window a lane, one page pool, or both.
///
/// Upstream: `load_ledger.zig:12  pub const Mode = enum { window, paged, mixed };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Window,
    Paged,
    Mixed,
}

/// The `requests` group: counts, queued prompt work and the host's lane
/// give-ups.
///
/// Upstream: `load_ledger.zig:15  pub const Requests = struct { ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requests {
    pub running: u32,
    pub waiting: u32,
    pub waiting_prompt_tokens: u64,
    /// Prompt tokens left in the passes filling now: 0 when none fills, `None`
    /// when one fills without progress.
    pub filling_left: Option<u64>,
    pub fill_unknown: bool,
    pub started: u64,
    pub requeued: u64,
    pub yields: u64,
    /// The queued requests by their stored wait reason: they sum to `waiting`.
    pub waiting_by_reason: [u32; reasons::WAITS],
    /// Requests the host took and ended failed, by reason.
    pub failures: [u64; reasons::FAILURES],
    /// Saved prefixes that could not be restored, so the request prefilled
    /// from zero and was served.
    pub restore_fallbacks: u64,
}

impl Default for Requests {
    /// Zig's field defaults (`load_ledger.zig:15`), notably
    /// `filling_left = 0` wrapped in `?u64` (`Some(0)`), not `None`.
    fn default() -> Self {
        Requests {
            running: 0,
            waiting: 0,
            waiting_prompt_tokens: 0,
            filling_left: Some(0),
            fill_unknown: false,
            started: 0,
            requeued: 0,
            yields: 0,
            waiting_by_reason: [0; reasons::WAITS],
            failures: [0; reasons::FAILURES],
            restore_fallbacks: 0,
        }
    }
}

impl Requests {
    /// The queued requests over every wait reason: `waiting` when each queued
    /// request holds one reason.
    ///
    /// Upstream: `load_ledger.zig:33  pub fn waitingTotal(r: Requests) u64`.
    pub fn waiting_total(&self) -> u64 {
        self.waiting_by_reason.iter().map(|&x| x as u64).sum()
    }
}

/// The `work` group: prompt and output tokens as they are computed, and the
/// engine time of their prompt calls.
///
/// Upstream: `load_ledger.zig:41  pub const Work = struct { ... }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub prefill_compute: u64,
    pub prefill_cache: u64,
    pub decode: u64,
    pub prefill_busy_ns: u64,
}

/// A page pool's census in tokens; `run` is `None` when the family needs no
/// contiguous run.
///
/// Upstream: `load_ledger.zig:44  pub const Pool = struct { ... }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pool {
    pub capacity: u64,
    pub available: u64,
    pub reclaimable: u64,
    pub promised: u64,
    pub run: Option<bool>,
}

/// The `capacity` group's host part; a paged mode also needs a published pool.
///
/// Upstream: `load_ledger.zig:47  pub const Capacity = struct { ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub mode: Mode,
    pub lanes_free: u32,
}

/// The host side of a ledger attachment: what `Ledger.attach` reads from
/// `Engine.info().lanes` and sends through the `Engine.load` slot
/// (`engine_api.zig:309`, `:335`).
///
/// Upstream stores a raw `api.Engine` and calls its `info`/`load` vtable
/// entries. Here the same seam is a trait object so the ledger owns a safe
/// `Arc` and never holds an unowned engine pointer.
pub trait LoadHost: Send + Sync {
    fn info(&self) -> Info;

    /// The server's load-ledger producer at attach, `None` at detach; a host
    /// drops its handle before this returns.
    fn load(&self, producer: Option<Producer>);
}

/// The state shared by the ledger and its producers.
struct Shared {
    state: Mutex<State>,
    instance: [u8; 32],
    start_s: i64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A host's handle on the ledger, valid until the next attach or detach.
///
/// Upstream: `load_ledger.zig:50  pub const Producer = struct { ledger, epoch }`.
/// The ledger pointer is an `Arc` here, and the epoch drops writes from a
/// stale handle exactly as upstream's check does.
#[derive(Clone)]
pub struct Producer {
    ledger: Arc<Shared>,
    pub epoch: u64,
}

impl Producer {
    /// The host's groups (`None`: a group it does not fill); dropped when the
    /// handle is stale.
    ///
    /// Upstream: `load_ledger.zig:55  pub fn publish`.
    pub fn publish(
        &self,
        requests: Option<Requests>,
        work: Option<Work>,
        capacity: Option<Capacity>,
    ) {
        let mut s = self.ledger.lock();
        if self.epoch != s.epoch {
            return;
        }
        s.cur.requests = requests;
        s.cur.work = work;
        s.cur.capacity = capacity;
    }

    /// The pool's census, from the thread that changed the pool; dropped when
    /// the handle is stale.
    ///
    /// Upstream: `load_ledger.zig:66  pub fn publishPool`.
    pub fn publish_pool(&self, pool: Pool) {
        let mut s = self.ledger.lock();
        if self.epoch != s.epoch {
            return;
        }
        s.cur.pool = Some(pool);
    }
}

/// One read of the whole ledger: server values always, each engine group when
/// an attached host fills it.
///
/// Upstream: `load_ledger.zig:76  pub const Snapshot = struct { ... }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Snapshot {
    pub instance: [u8; 32],
    pub start_s: i64,
    pub parked: bool,
    pub lanes: u32,
    pub http: [u32; GROUPS],
    /// What clients were refused, by code: the server counts these, attached
    /// engine or not.
    pub refusals: [u64; reasons::REFUSALS],
    /// Failures the server answered without the host (`engine_stale`);
    /// `failed` adds the host's.
    pub failures: [u64; reasons::FAILURES],
    pub requests: Option<Requests>,
    pub work: Option<Work>,
    pub capacity: Option<Capacity>,
    pub pool: Option<Pool>,
}

impl Snapshot {
    /// Upstream: `load_ledger.zig:91  pub fn active`.
    pub fn active(&self, g: RouteGroup) -> u32 {
        self.http[g as usize]
    }

    /// Requests that ended failed for `r`: the server's count and the
    /// attached host's.
    ///
    /// Upstream: `load_ledger.zig:96  pub fn failed`.
    pub fn failed(&self, r: Failure) -> u64 {
        let host = self
            .requests
            .map_or(0, |q| q.failures[r as usize]);
        self.failures[r as usize] + host
    }
}

/// The groups one producer published, or the folded counters of hosts detached
/// before.
#[derive(Clone, Copy, Default)]
struct Groups {
    requests: Option<Requests>,
    work: Option<Work>,
    capacity: Option<Capacity>,
    pool: Option<Pool>,
}

struct State {
    parked: bool,
    lanes: u32,
    http: [u32; GROUPS],
    refusals: [u64; reasons::REFUSALS],
    failures: [u64; reasons::FAILURES],
    /// Raised by every attach and detach: a handle from before it writes
    /// nothing.
    epoch: u64,
    attached: Option<Arc<dyn LoadHost>>,
    cur: Groups,
    /// Counters of hosts detached before, added to every read.
    base: Groups,
}

/// Upstream: `load_ledger.zig:104  pub const Ledger = struct { ... }`.
pub struct Ledger {
    /// Held across a whole attach or detach, host callback included; hosts
    /// never take it.
    life: Mutex<()>,
    shared: Arc<Shared>,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger::new()
    }
}

impl Ledger {
    /// A ledger with a fresh instance id and the process's start time.
    ///
    /// Upstream: `load_ledger.zig:124  pub fn init(io)`.
    pub fn new() -> Ledger {
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).expect("the OS random source");
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut instance = [0u8; 32];
        for (i, &byte) in bytes.iter().enumerate() {
            instance[2 * i] = HEX[(byte >> 4) as usize];
            instance[2 * i + 1] = HEX[(byte & 0xf) as usize];
        }
        let start_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Ledger {
            life: Mutex::new(()),
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    parked: false,
                    lanes: 0,
                    http: [0; GROUPS],
                    refusals: [0; reasons::REFUSALS],
                    failures: [0; reasons::FAILURES],
                    epoch: 0,
                    attached: None,
                    cur: Groups::default(),
                    base: Groups {
                        requests: Some(Requests::default()),
                        work: Some(Work::default()),
                        capacity: None,
                        pool: None,
                    },
                }),
                instance,
                start_s,
            }),
        }
    }

    /// The instance id of this ledger.
    pub fn instance(&self) -> [u8; 32] {
        self.shared.instance
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.shared.lock()
    }

    /// `host` becomes the producer: a new epoch, no engine values until it
    /// publishes, its handle through `load`.
    ///
    /// Upstream: `load_ledger.zig:131  pub fn attach`.
    pub fn attach(&self, host: Arc<dyn LoadHost>) {
        let _life = self.life.lock().unwrap_or_else(|e| e.into_inner());
        self.detach_held(false); // one producer at a time: an engine still attached stops first
        let lanes = host.info().lanes;
        let producer = {
            let mut s = self.lock();
            s.epoch = s.epoch.wrapping_add(1);
            s.cur = Groups::default();
            s.parked = false;
            s.lanes = lanes;
            s.attached = Some(Arc::clone(&host));
            Producer {
                ledger: Arc::clone(&self.shared),
                epoch: s.epoch,
            }
        };
        host.load(Some(producer));
    }

    /// The attached engine stops producing before it closes: its counters fold
    /// into `base`, its gauges go absent.
    ///
    /// Upstream: `load_ledger.zig:148  pub fn detach`.
    pub fn detach(&self, parked: bool) {
        let _life = self.life.lock().unwrap_or_else(|e| e.into_inner());
        self.detach_held(parked);
    }

    /// `detach` under `life`, which keeps a whole attach or detach, callback
    /// included, apart from another.
    ///
    /// Upstream: `load_ledger.zig:155  fn detachHeld`.
    fn detach_held(&self, parked: bool) {
        let host = {
            let mut s = self.lock();
            match s.attached.take() {
                Some(host) => host,
                None => return,
            }
        };
        host.load(None); // the host drops its handle before this returns
        let mut s = self.lock();
        s.epoch = s.epoch.wrapping_add(1);
        let cur = s.cur;
        fold(&mut s.base, cur);
        s.cur = Groups::default();
        s.parked = parked;
    }

    /// The idle unload's close is done and a request can reload the engine:
    /// only now does the ledger read parked.
    ///
    /// Upstream: `load_ledger.zig:170  pub fn markParked`.
    pub fn mark_parked(&self) {
        let mut s = self.lock();
        if s.attached.is_none() {
            s.parked = true;
        }
    }

    /// A model request of `g` starts; `leave` ends it.
    ///
    /// Upstream: `load_ledger.zig:177  pub fn enter`.
    pub fn enter(&self, g: RouteGroup) {
        let mut s = self.lock();
        s.http[g as usize] += 1;
    }

    /// Upstream: `load_ledger.zig:183  pub fn leave`.
    pub fn leave(&self, g: RouteGroup) {
        let mut s = self.lock();
        let slot = &mut s.http[g as usize];
        *slot = slot.saturating_sub(1);
    }

    /// A client was refused with `r`'s code.
    ///
    /// Upstream: `load_ledger.zig:190  pub fn refused`.
    pub fn refused(&self, r: Refusal) {
        let mut s = self.lock();
        s.refusals[r as usize] += 1;
    }

    /// A request ended failed for `r` before the host took it (the server's
    /// own count).
    ///
    /// Upstream: `load_ledger.zig:197  pub fn failed`.
    pub fn failed(&self, r: Failure) {
        let mut s = self.lock();
        s.failures[r as usize] += 1;
    }

    /// The ledger at one instant; counters carry every earlier host's.
    ///
    /// Upstream: `load_ledger.zig:204  pub fn read`.
    pub fn read(&self) -> Snapshot {
        let s = self.lock();
        let mut snapshot = Snapshot {
            instance: self.shared.instance,
            start_s: self.shared.start_s,
            parked: s.parked,
            lanes: s.lanes,
            http: s.http,
            refusals: s.refusals,
            failures: s.failures,
            requests: None,
            work: None,
            capacity: None,
            pool: None,
        };
        if let Some(r) = s.cur.requests {
            debug_assert_eq!(r.waiting_total(), r.waiting as u64); // one stored reason a queued request
            let base = s.base.requests.unwrap_or_default();
            snapshot.requests = Some(add_requests(r, base));
        }
        if let Some(w) = s.cur.work {
            let base = s.base.work.unwrap_or_default();
            snapshot.work = Some(add_work(w, base));
        }
        if let Some(c) = s.cur.capacity {
            if c.mode == Mode::Window || s.cur.pool.is_some() {
                snapshot.capacity = Some(c);
                snapshot.pool = s.cur.pool;
            }
        }
        snapshot
    }
}

/// A detached host's counters into `base`; its gauges are dropped.
///
/// Upstream: `load_ledger.zig:222  fn fold`.
fn fold(base: &mut Groups, cur: Groups) {
    if let Some(r) = cur.requests {
        let b = base.requests.get_or_insert_with(Requests::default);
        b.started += r.started;
        b.requeued += r.requeued;
        b.yields += r.yields;
        for (x, y) in b.failures.iter_mut().zip(r.failures) {
            *x += y;
        }
        b.restore_fallbacks += r.restore_fallbacks;
    }
    if let Some(w) = cur.work {
        let b = base.work.get_or_insert_with(Work::default);
        *b = add_work(w, *b);
    }
}

/// `r`'s gauges with `base`'s counters added to its own.
///
/// Upstream: `load_ledger.zig:235  fn addRequests`.
fn add_requests(r: Requests, base: Requests) -> Requests {
    let mut out = r;
    out.started += base.started;
    out.requeued += base.requeued;
    out.yields += base.yields;
    for (x, y) in out.failures.iter_mut().zip(base.failures) {
        *x += y;
    }
    out.restore_fallbacks += base.restore_fallbacks;
    out
}

/// Upstream: `load_ledger.zig:245  fn addWork`.
fn add_work(w: Work, base: Work) -> Work {
    Work {
        prefill_compute: w.prefill_compute + base.prefill_compute,
        prefill_cache: w.prefill_cache + base.prefill_cache,
        decode: w.decode + base.decode,
        prefill_busy_ns: w.prefill_busy_ns + base.prefill_busy_ns,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// An engine that keeps the producer handle the ledger gives it.
    ///
    /// Upstream: `load_ledger_test.zig:7  const Fake = struct { ... }`.
    #[derive(Default)]
    struct Fake {
        producer: Mutex<Option<Producer>>,
        calls: AtomicU32,
    }

    impl Fake {
        fn new() -> Arc<Fake> {
            Arc::new(Fake::default())
        }

        fn producer(&self) -> Option<Producer> {
            self.producer.lock().unwrap().clone()
        }

        fn calls(&self) -> u32 {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl LoadHost for Fake {
        fn info(&self) -> Info {
            Info {
                lanes: 4,
                ..Info::default()
            }
        }

        fn load(&self, p: Option<Producer>) {
            *self.producer.lock().unwrap() = p;
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Upstream: `load_ledger_test.zig:32` "a producer's writes reach the
    /// ledger until it detaches; a second detach calls no host".
    #[test]
    fn a_producer_s_writes_reach_the_ledger_until_it_detaches_a_second_detach_calls_no_host() {
        let l = Ledger::new();
        let f = Fake::new();
        l.attach(f.clone());
        assert_eq!(l.read().lanes, 4);
        let p = f.producer().unwrap();
        p.publish(
            Some(Requests {
                running: 2,
                started: 5,
                ..Requests::default()
            }),
            Some(Work {
                decode: 7,
                ..Work::default()
            }),
            Some(Capacity {
                mode: Mode::Window,
                lanes_free: 2,
            }),
        );
        let live = l.read();
        assert_eq!(live.requests.unwrap().running, 2);
        assert_eq!(live.work.unwrap().decode, 7);
        assert_eq!(live.capacity.unwrap().mode, Mode::Window);
        l.detach(true);
        assert!(f.producer().is_none());
        assert_eq!(f.calls(), 2);
        // a stale handle writes nothing
        p.publish(
            Some(Requests {
                running: 9,
                ..Requests::default()
            }),
            None,
            None,
        );
        let parked = l.read();
        assert!(parked.parked);
        assert!(parked.requests.is_none());
        assert!(parked.work.is_none());
        assert!(parked.capacity.is_none());
        l.detach(false);
        assert_eq!(f.calls(), 2);
    }

    /// Upstream: `load_ledger_test.zig:53` "counters continue across a detach
    /// and the next host's attach; the instance stays".
    #[test]
    fn counters_continue_across_a_detach_and_the_next_host_s_attach_the_instance_stays() {
        let l = Ledger::new();
        let id = l.instance();
        assert_eq!(
            id.iter()
                .filter(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                .count(),
            32
        );
        let first = Fake::new();
        l.attach(first.clone());
        first.producer().unwrap().publish(
            Some(Requests {
                running: 3,
                started: 10,
                requeued: 1,
                yields: 2,
                ..Requests::default()
            }),
            Some(Work {
                prefill_compute: 100,
                prefill_busy_ns: 50,
                ..Work::default()
            }),
            None,
        );
        l.detach(true);
        let second = Fake::new();
        l.attach(second.clone());
        let empty = l.read();
        assert!(!empty.parked);
        assert!(empty.requests.is_none());
        second.producer().unwrap().publish(
            Some(Requests {
                running: 1,
                started: 4,
                ..Requests::default()
            }),
            Some(Work {
                prefill_compute: 20,
                prefill_busy_ns: 5,
                ..Work::default()
            }),
            None,
        );
        let s = l.read();
        assert_eq!(s.requests.unwrap().running, 1); // a gauge is the live host's alone
        assert_eq!(s.requests.unwrap().started, 14);
        assert_eq!(s.requests.unwrap().requeued, 1);
        assert_eq!(s.requests.unwrap().yields, 2);
        assert_eq!(s.work.unwrap().prefill_compute, 120);
        assert_eq!(s.work.unwrap().prefill_busy_ns, 55);
        assert_eq!(s.instance, id);
    }

    /// Upstream: `load_ledger_test.zig:76` "attaching a second engine stops
    /// the first one's handle".
    #[test]
    fn attaching_a_second_engine_stops_the_first_one_s_handle() {
        let l = Ledger::new();
        let first = Fake::new();
        let second = Fake::new();
        l.attach(first.clone());
        let stale = first.producer().unwrap();
        stale.publish(
            Some(Requests {
                started: 3,
                ..Requests::default()
            }),
            None,
            None,
        );
        l.attach(second.clone());
        assert!(first.producer().is_none());
        stale.publish(
            Some(Requests {
                running: 8,
                started: 99,
                ..Requests::default()
            }),
            None,
            None,
        );
        second.producer().unwrap().publish(
            Some(Requests {
                running: 1,
                ..Requests::default()
            }),
            None,
            None,
        );
        let s = l.read();
        assert_eq!(s.requests.unwrap().running, 1);
        assert_eq!(s.requests.unwrap().started, 3);
    }

    /// Upstream: `load_ledger_test.zig:92` "a paged capacity reads absent
    /// until its pool is published".
    #[test]
    fn a_paged_capacity_reads_absent_until_its_pool_is_published() {
        let l = Ledger::new();
        let f = Fake::new();
        l.attach(f.clone());
        let p = f.producer().unwrap();
        p.publish(
            Some(Requests::default()),
            None,
            Some(Capacity {
                mode: Mode::Paged,
                lanes_free: 4,
            }),
        );
        assert!(l.read().capacity.is_none());
        p.publish_pool(Pool {
            capacity: 1024,
            available: 512,
            reclaimable: 256,
            promised: 64,
            run: None,
        });
        let s = l.read();
        assert_eq!(s.capacity.unwrap().mode, Mode::Paged);
        assert_eq!(s.pool.unwrap().available, 512);
    }

    /// Upstream: `load_ledger_test.zig:105` "route groups count requests in
    /// progress".
    #[test]
    fn route_groups_count_requests_in_progress() {
        let l = Ledger::new();
        l.enter(RouteGroup::ChatCompletions);
        l.enter(RouteGroup::ChatCompletions);
        l.enter(RouteGroup::Responses);
        l.leave(RouteGroup::ChatCompletions);
        let s = l.read();
        assert_eq!(s.active(RouteGroup::ChatCompletions), 1);
        assert_eq!(s.active(RouteGroup::Responses), 1);
        assert_eq!(s.active(RouteGroup::Other), 0);
    }
}
