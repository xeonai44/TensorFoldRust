//! The paged KV pool's sizing: a layout's groups and pages, the budget the
//! room pays for, and the plan.
//!
//! Port of `zig/src/core/kv_pool.zig:13-187` (the sizing half). The lease,
//! table and pool follow.

use crate::kv_groups::{self as groups, Group};
use crate::kv_pool_retire::{self as retirement, Retired};
use crate::kv_reclaim::{Chain, Reclaim};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Slots a plan sets aside for snapshots when the caller names no count
/// (kv_pool.zig:76).
pub const MOST_SNAPS: usize = 64;

/// A stream's reservation: pages promised but not yet taken, and the pages
/// it holds in token order (kv_pool.zig:190 Lease).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lease {
    pub promised: usize,
    pub ids: Vec<u32>,
}

/// The bytes of a stream's caches and pages (kv_pool.zig:13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// Bytes a stream holds whatever its length: recurrent states, window
    /// scratch, its page table.
    pub fixed_bytes: u64,
    /// Bytes one token adds across every paged cache and layer.
    pub token_bytes: u64,
    /// Tokens a page holds.
    pub page_tokens: u32,
    /// Bytes of one kept snapshot's slot, outside the pages.
    pub snap_bytes: u64,
    /// Bytes a running stream takes from the pages beside its keys and values.
    pub run_bytes: u64,
    /// Layers `token_bytes` spans (0: not named, one row a token).
    pub full_layers: u32,
    /// A sliding window's rows outside the pool.
    pub window: Option<Group>,
}

impl Layout {
    /// A layout whose full group is `full`, sized by its bytes a row over its
    /// layers (kv_pool.zig:30).
    pub fn of_rows(full: Group, page_tokens: u32, fixed_bytes: u64, snap_bytes: u64) -> Layout {
        Layout {
            fixed_bytes,
            token_bytes: full.bytes(),
            page_tokens,
            snap_bytes,
            run_bytes: 0,
            full_layers: full.layers,
            window: None,
        }
    }

    /// The pool's one group: every row of every paged layer (kv_pool.zig:35).
    pub fn group(&self) -> Group {
        let n = self.full_layers.max(1);
        Group {
            kind: groups::Kind::Full,
            row: self.token_bytes / u64::from(n),
            layers: n,
        }
    }

    /// The groups the load report shows (kv_pool.zig:41).
    pub fn shape(&self) -> groups::Shape {
        groups::Shape {
            full: self.group(),
            named: self.full_layers > 0,
            page_rows: self.page_tokens,
            window: self.window,
            run: self.run_bytes,
            snap: self.snap_bytes,
        }
    }

    pub fn page_bytes(&self) -> u64 {
        self.token_bytes * u64::from(self.page_tokens)
    }

    /// Pages `tokens` rows take (kv_pool.zig:50).
    ///
    /// # Panics
    /// When the layout has no page tokens.
    pub fn pages(&self, tokens: u64) -> usize {
        tokens.div_ceil(u64::from(self.page_tokens)) as usize
    }

    /// Pages a request reserves at admission: its prompt, its reply and one
    /// last verify window, and its run (kv_pool.zig:55).
    pub fn need(&self, prompt: u64, max_tokens: u64, window: u64) -> usize {
        self.pages(prompt + max_tokens + window) + self.run_pages()
    }

    /// Consecutive pages a running stream's `run_bytes` take
    /// (kv_pool.zig:60).
    pub fn run_pages(&self) -> usize {
        groups::state(self.run_bytes, self.page_bytes()).pages as usize
    }
}

/// A family whose unpaged streams allocate a request's rows at open
/// (kv_pool.zig:66).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerRequest {
    pub layout: Layout,
    /// Rows past the reply: the widest drafted or verify pass.
    pub lookahead: u32,
    /// Buffers that grow with the stream cap but belong to no request.
    pub scratch: u64,
}

/// The --prompt-cache-gib whose bytes hold `states` slots of `slot` bytes,
/// rounded up to a whole GiB (kv_pool.zig:79).
pub fn holding_gib(states: usize, slot: u64) -> u64 {
    (states as u64 * slot + (1 << 30) - 1) >> 30
}

/// What the room at load pays for, in order: the engine's own sequence, the
/// other streams, the prompt cache (kv_pool.zig:84).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    /// What the device grants past the weights.
    pub room: u64,
    /// The engine's own sequence, counted once.
    pub engine: u64,
    /// Streams asked for, the engine's own among them.
    pub lanes: u32,
    /// --parallel named a number: refuse rather than serve fewer.
    pub fixed: bool,
    /// The prompt cache's budget: its snapshot slots and its copied KV.
    pub cache: u64,
    /// Snapshot slots (none: half the cache's bytes in slots); MOST_SNAPS at most.
    pub snaps: Option<usize>,
    /// Rows one stream holds at most (0: no bound).
    pub window: u64,
    /// The engine's own rows are pages too.
    pub engine_paged: bool,
    /// Parts per million of the cache that kept states hold as pool pages.
    pub kept_ppm: u32,
    /// TF_KV_SHARE with a slot a state: `snaps` slots at most.
    pub slots_only: bool,
    /// --prompt-cache-gib named the cache.
    pub asked: bool,
}

/// The streams served, the cache's slots and copied-KV bytes, and the pages
/// left for the streams (kv_pool.zig:110).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub lanes: u32,
    pub snaps: usize,
    pub copied: u64,
    pub pages: usize,
    /// The cache bytes made pages.
    pub kept: u64,
    /// The cache bytes the windows past the engine's own took before it.
    pub taken: u64,
}

/// Why the pool cannot be planned (kv_pool.zig:127).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoStream,
    TooMany,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoStream => "NoStream",
            Error::TooMany => "TooMany",
        })
    }
}

impl std::error::Error for Error {}

/// The prompt cache's split: slots for its snapshots, the rest for their
/// copied KV rows (kv_pool.zig:120).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub snaps: usize,
    pub copied: u64,
}

pub fn split(cache: u64, snap_bytes: u64, named: Option<usize>) -> Split {
    if snap_bytes == 0 {
        // a family without slots: its states are all copies
        return Split {
            snaps: 0,
            copied: cache,
        };
    }
    let snaps = MOST_SNAPS
        .min(named.unwrap_or((cache / 2 / snap_bytes) as usize))
        .min((cache / snap_bytes) as usize);
    Split {
        snaps,
        copied: if snaps > 0 {
            cache - snaps as u64 * snap_bytes
        } else {
            0
        },
    }
}

/// The pool as `room - engine - (lanes - 1) x fixed - snaps x snap_bytes -
/// copied`, a page a stream beside it at least (kv_pool.zig:127).
///
/// # Errors
/// [`Error::NoStream`] when the room cannot hold the engine, or no lanes;
/// [`Error::TooMany`] when a fixed lane count does not fit.
pub fn plan(l: &Layout, b: &Budget) -> Result<Plan, Error> {
    let own = own_pages(l, b);
    if b.engine + own > b.room || b.lanes == 0 {
        return Err(Error::NoStream);
    }
    let mut left = b.room - b.engine - own;
    let extra: u64 = u64::from(b.lanes) - 1;
    let each = l.fixed_bytes + (1 + l.run_pages() as u64) * l.page_bytes();
    let fit = extra.min(left / each);
    if fit < extra && b.fixed {
        return Err(Error::TooMany);
    }
    left -= fit * l.fixed_bytes;
    // TF_KV_SHARE's slots, where an asked cache goes
    let first: u64 = if b.slots_only && !b.asked {
        split(
            b.cache.min(left.saturating_sub(held(l, b, fit, 0))),
            l.snap_bytes,
            b.snaps,
        )
        .snaps as u64
            * l.snap_bytes
    } else {
        0
    };
    // what the windows past the engine's own and the rest of the cache share
    let rest = left - first;
    let cache = first
        + (b.cache - first).min(rest.saturating_sub(held(l, b, fit, windows(l, b, rest) - 1)));
    // what the windows past the engine's own took
    let taken = first + (b.cache - first).min(rest.saturating_sub(held(l, b, fit, 0))) - cache;
    let kept = if b.slots_only {
        cache - split(cache, l.snap_bytes, b.snaps).snaps as u64 * l.snap_bytes
    } else {
        let ppm = u64::from(b.kept_ppm);
        cache / 1_000_000 * ppm + cache % 1_000_000 * ppm / 1_000_000
    };
    let c = split(cache - kept, l.snap_bytes, b.snaps);
    left -= c.snaps as u64 * l.snap_bytes + c.copied;
    let most: u64 = if b.window > 0 {
        (fit + u64::from(b.engine_paged)) * l.pages(b.window) as u64
            + fit * l.run_pages() as u64
            + kept / l.page_bytes()
    } else {
        u64::MAX
    };
    Ok(Plan {
        lanes: (1 + fit) as u32,
        snaps: c.snaps,
        copied: c.copied,
        pages: ((left + own) / l.page_bytes()).min(most) as usize,
        kept,
        taken,
    })
}

/// Whether `b.cache` fits whole in what `plan` leaves it (kv_pool.zig:148).
pub fn holds(l: &Layout, b: &Budget) -> bool {
    let own = own_pages(l, b);
    if b.engine + own > b.room || b.lanes == 0 {
        return false;
    }
    let left = b.room - b.engine - own;
    let each = l.fixed_bytes + (1 + l.run_pages() as u64) * l.page_bytes();
    let fit = (u64::from(b.lanes) - 1).min(left / each);
    // what the cache and the pages share, as in plan
    let rest = left - fit * l.fixed_bytes;
    rest.saturating_sub(held(l, b, fit, windows(l, b, rest) - 1)) >= b.cache
}

/// The --prompt-cache-gib for `n` slots where `b` plans, when asking it keeps
/// all n (else none), and the most it holds (kv_pool.zig:159).
pub fn holding(l: &Layout, b: &Budget, n: usize) -> (Option<u64>, usize) {
    let gib = holding_gib(n, l.snap_bytes);
    // an asked cache comes before every window but the engine's own
    let mut asked = *b;
    asked.asked = true;
    asked.snaps = Some(n);
    asked.cache = gib << 30;
    // clipped to the rest: all n short of the whole GiB
    let keeps = plan(l, &asked).map(|p| p.snaps).unwrap_or(0);
    if keeps >= n {
        return (Some(gib), n);
    }
    asked.cache = u64::MAX;
    (None, plan(l, &asked).map(|p| p.snaps).unwrap_or(0))
}

/// The pages the cache leaves the other streams: a page and a run each, or
/// `more` windows if those are more (kv_pool.zig:172).
fn held(l: &Layout, b: &Budget, fit: u64, more: u64) -> u64 {
    (fit * (1 + l.run_pages() as u64)).max(more * l.pages(b.window) as u64) * l.page_bytes()
}

/// Windows set aside before the cache, the engine's own among them
/// (kv_pool.zig:177).
fn windows(l: &Layout, b: &Budget, rest: u64) -> u64 {
    if !b.engine_paged || b.window == 0 || b.asked {
        // an asked cache comes before all but the engine's own
        return 1;
    }
    let own = own_pages(l, b);
    let room = u64::from(b.lanes).min(1 + (b.room - own) / (own + l.fixed_bytes));
    match rest.checked_div(own) {
        None => room,
        Some(share) => room.min(1 + share),
    }
}

/// The bytes of the engine's own window as pages, set aside first when its
/// rows are pages (kv_pool.zig:185).
fn own_pages(l: &Layout, b: &Budget) -> u64 {
    if b.engine_paged {
        l.pages(b.window) as u64 * l.page_bytes()
    } else {
        0
    }
}

/// A pool's lane-memory refusal (kv_pool.zig's `error.LaneMemory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneMemory;

impl std::fmt::Display for LaneMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LaneMemory")
    }
}

impl std::error::Error for LaneMemory {}

/// Releasing a page no holder past its leases holds (kv_pool.zig:348).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotHeld;

/// A take past the lease's promise (kv_pool.zig:409).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PastReservation;

/// A cover's refusal: the take's or the table's.
pub enum CoverError {
    PastReservation,
    Table(Box<dyn std::error::Error>),
}

impl From<PastReservation> for CoverError {
    fn from(_: PastReservation) -> Self {
        CoverError::PastReservation
    }
}

impl std::fmt::Display for CoverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoverError::PastReservation => f.write_str("PastReservation"),
            CoverError::Table(e) => e.fmt(f),
        }
    }
}

impl std::fmt::Debug for CoverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

/// Where a stream's page table goes on the device (kv_pool.zig:196 Table);
/// upstream's function pointer and ctx are the trait.
pub trait Table {
    fn write(&mut self, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>>;
}

/// Called after each outermost change to the pool's counts
/// (kv_pool.zig:211).
pub type Notify = Box<dyn Fn(&Pool)>;

/// What an idle pool must show (kv_pool.zig:227).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub total: usize,
    pub free: usize,
    pub promised: usize,
    pub kept: usize,
    pub leased: usize,
    pub pending: usize,
}

/// The pool's counts snapshot for its ledger view (safe replacement for
/// upstream's `Counted.read` ctx pointer into `Pool`).
pub(crate) struct PoolCounts {
    total: AtomicUsize,
    available: AtomicUsize,
    reclaimable: AtomicUsize,
    unit: AtomicU64,
}

impl Default for PoolCounts {
    fn default() -> PoolCounts {
        PoolCounts {
            total: AtomicUsize::new(0),
            available: AtomicUsize::new(0),
            reclaimable: AtomicUsize::new(0),
            unit: AtomicU64::new(1),
        }
    }
}

impl PoolCounts {
    fn publish(&self, p: &Pool) {
        self.total.store(p.total(), Ordering::Release);
        self.available.store(p.available(), Ordering::Release);
        self.reclaimable.store(p.reclaimable(), Ordering::Release);
        self.unit.store(p.unit(), Ordering::Release);
    }

    pub(crate) fn read(&self) -> (usize, usize, usize, u64) {
        (
            self.total.load(Ordering::Acquire),
            self.available.load(Ordering::Acquire),
            self.reclaimable.load(Ordering::Acquire),
            self.unit.load(Ordering::Acquire),
        )
    }
}

/// A pool's gate to a ledger and the host identity that counts it (safe
/// replacement for upstream's `Pool.host`/`Pool.ledger` raw pointers).
type LedgerGate = Box<dyn Fn(usize) -> usize + Send + Sync>;

#[derive(Default)]
struct LinkInner {
    host: Option<usize>,
    gate: Option<LedgerGate>,
}

#[derive(Default)]
pub(crate) struct PoolLink {
    inner: Mutex<LinkInner>,
}

impl PoolLink {
    fn host_id(&self) -> Option<usize> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).host
    }

    fn ledger_attached(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gate
            .is_some()
    }

    fn want(&self, n: usize) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match &inner.gate {
            Some(gate) => gate(n),
            None => n,
        }
    }

    fn attach(&self, host: Option<usize>, gate: LedgerGate) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.host = host;
        inner.gate = Some(gate);
    }

    pub(crate) fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.host = None;
        inner.gate = None;
    }
}

/// The core owner of page ids: holders a page, the free list and the promised
/// count (kv_pool.zig:230 Pool).
#[derive(Default)]
pub struct Pool {
    /// Holders a page: each lease that maps it once, the store once.
    pub refs: Vec<u32>,
    /// Of those, the leases'.
    pub leased: Vec<u32>,
    /// A stack of free ids, `nfree` deep.
    pub free: Vec<u32>,
    pub nfree: usize,
    pub promised: usize,
    /// One non-lease holder, so eviction can free the page.
    pub nreclaimable: usize,
    /// Pages with a holder beyond their leases; may also be leased.
    pub nkept: usize,
    /// Pages mapped by at least one lease, counted once.
    pub nleased: usize,
    pub page_bytes: u64,
    /// The stores a promise or a hold asks, in the order they joined.
    pub reclaims: Chain,
    pub notify: Option<Notify>,
    /// The lane host's ledger and host identity counting this pool; none: the
    /// pool's own pages (upstream `host` + `ledger`).
    pub(crate) link: Arc<PoolLink>,
    /// The counts snapshot its ledger view reads.
    pub(crate) counts: Arc<PoolCounts>,
    /// Public changes in progress: the outermost one notifies.
    pub depth: u8,
    /// Pages a lease gave back mid-stream, until their readers are done.
    pub retired: Retired,
    pub freed: Option<Box<dyn Fn(u32)>>,
}

impl Pool {
    /// `count` pages, page 0 taken first (kv_pool.zig:249 init).
    pub fn init(count: usize, page_bytes: u64) -> Pool {
        let mut free = vec![0u32; count];
        for (i, f) in free.iter_mut().enumerate() {
            *f = (count - 1 - i) as u32;
        }
        let pool = Pool {
            free,
            nfree: count,
            page_bytes,
            refs: vec![0; count],
            leased: vec![0; count],
            ..Pool::default()
        };
        pool.publish_counts();
        pool
    }

    pub fn total(&self) -> usize {
        self.refs.len()
    }

    /// Pages free and not promised to a stream.
    pub fn available(&self) -> usize {
        self.nfree - self.promised
    }

    /// Pages the store alone holds whose readers are done.
    pub fn reclaimable(&self) -> usize {
        self.nreclaimable - retirement::waiting(self)
    }

    /// Whether `need` pages could be promised now, the store's idle pages
    /// counted.
    pub fn fits(&self, need: usize) -> bool {
        self.available() + self.reclaimable() >= self.want(need)
    }

    /// The available pages at which `n` more fit: the ledger's answer, or
    /// `n` on the pool's own pages (kv_pool.zig:288).
    fn want(&self, n: usize) -> usize {
        self.publish_counts();
        self.link.want(n)
    }

    /// The host identity counting this pool (upstream `Pool.host`).
    pub fn host_id(&self) -> Option<usize> {
        self.link.host_id()
    }

    /// Whether a ledger gate admits this pool's promises (upstream
    /// `Pool.ledger != null`).
    pub fn ledger_attached(&self) -> bool {
        self.link.ledger_attached()
    }

    pub(crate) fn ledger_parts(&self) -> (Arc<PoolLink>, Arc<PoolCounts>) {
        (Arc::clone(&self.link), Arc::clone(&self.counts))
    }

    pub(crate) fn publish_counts(&self) {
        self.counts.publish(self);
    }

    pub(crate) fn install_gate(&mut self, host: Option<usize>, gate: LedgerGate) {
        self.publish_counts();
        self.link.attach(host, gate);
    }

    /// A page's bytes as a ledger counts them, one at least.
    pub fn unit(&self) -> u64 {
        self.page_bytes.max(1)
    }

    /// The counts an idle server logs (kv_pool.zig:300).
    pub fn census(&self) -> Census {
        Census {
            total: self.total(),
            free: self.nfree,
            promised: self.promised,
            kept: self.nkept,
            leased: self.nleased,
            pending: self.retired.pending.len(),
        }
    }

    /// Ownership changes update page classes once (kv_pool.zig:305).
    fn ownership(&mut self, id: usize, refs: u32, leased: u32) {
        let r = self.refs[id];
        let l = self.leased[id];
        self.nreclaimable = self.nreclaimable - usize::from(r == 1 && l == 0)
            + usize::from(refs == 1 && leased == 0);
        self.nkept = self.nkept - usize::from(r > l) + usize::from(refs > leased);
        self.nleased = self.nleased - usize::from(l > 0) + usize::from(leased > 0);
        self.refs[id] = refs;
        self.leased[id] = leased;
    }

    /// A lease gives back its reference; its last reference frees the page, or
    /// holds it while its readers run (kv_pool.zig:316).
    ///
    /// # Panics
    /// When the page has no lease to give back.
    pub fn unlease(&mut self, id: u32) {
        let i = id as usize;
        if self.leased[i] == 0 || self.refs[i] < self.leased[i] {
            panic!("kv pool: page {id} released with no holder");
        }
        self.ownership(i, self.refs[i] - 1, self.leased[i] - 1);
        if self.refs[i] == 0 {
            retirement::free_or_pend(self, id);
        }
        self.publish_counts();
    }

    pub fn idle(&self) -> bool {
        let c = self.census();
        c.promised == 0 && c.leased == 0 && retirement::idle(self) && c.free + c.kept == c.total
    }

    /// How many hold the page: each lease that maps it, and the store.
    pub fn holders(&self, id: u32) -> u32 {
        self.refs[id as usize]
    }

    /// One more holder of a held page (kv_pool.zig:333).
    ///
    /// # Panics
    /// When the page is free.
    pub fn retain(&mut self, id: u32) {
        self.enter();
        let i = id as usize;
        if self.refs[i] == 0 {
            panic!("kv pool: page {id} retained while free");
        }
        self.ownership(i, self.refs[i] + 1, self.leased[i]);
        self.leave();
    }

    /// One holder fewer; the last one's release frees the page
    /// (kv_pool.zig:341).
    ///
    /// # Panics
    /// When nobody holds the page.
    pub fn release(&mut self, id: u32) {
        self.enter();
        if self.drop(id).is_err() {
            panic!("kv pool: page {id} released with no holder");
        }
        self.leave();
    }

    /// \[`release`\] as an error when no holder but the leases' holds the page
    /// (kv_pool.zig:348).
    ///
    /// # Errors
    /// [`NotHeld`] when only the leases hold it.
    pub fn drop(&mut self, id: u32) -> Result<(), NotHeld> {
        self.enter();
        let out = self.drop_inner(id);
        self.leave();
        out
    }

    fn drop_inner(&mut self, id: u32) -> Result<(), NotHeld> {
        let i = id as usize;
        if self.refs[i] <= self.leased[i] {
            return Err(NotHeld);
        }
        self.ownership(i, self.refs[i] - 1, self.leased[i]);
        if self.refs[i] == 0 {
            retirement::free_or_pend(self, id);
        }
        Ok(())
    }

    /// Promise `n` more pages to `l`, the store reclaiming first if it must
    /// (kv_pool.zig:357).
    ///
    /// # Errors
    /// [`LaneMemory`] when they do not fit.
    pub fn promise(&mut self, l: &mut Lease, n: usize) -> Result<(), LaneMemory> {
        self.enter();
        let out = self.promise_inner(l, n);
        self.leave();
        out
    }

    fn promise_inner(&mut self, l: &mut Lease, n: usize) -> Result<(), LaneMemory> {
        self.reclaim_for(n);
        if self.available() < self.want(n) {
            return Err(LaneMemory);
        }
        // a sub-count of the ledger's: it passed the ledger's test above
        self.promised += n;
        l.promised += n;
        Ok(())
    }

    /// `out.len()` free pages the store holds itself (kv_pool.zig:367).
    pub fn hold(&mut self, out: &mut [u32]) -> bool {
        self.enter();
        let taken = self.hold_inner(out);
        self.leave();
        taken
    }

    fn hold_inner(&mut self, out: &mut [u32]) -> bool {
        self.reclaim_for(out.len());
        if self.available() < self.want(out.len()) {
            return false;
        }
        for id in out.iter_mut() {
            self.nfree -= 1;
            *id = self.free[self.nfree];
            self.ownership(*id as usize, 1, 0);
        }
        true
    }

    /// `r` joins the stores a promise or a hold asks (kv_pool.zig:381).
    ///
    /// # Errors
    /// The chain's refusal for a repeat or a full chain.
    pub fn join_reclaim(
        &mut self,
        r: Box<dyn Reclaim>,
    ) -> Result<(), crate::kv_reclaim::ChainError> {
        self.reclaims.join(r)
    }

    /// The store at index `i` leaves the chain (kv_pool.zig:386).
    pub fn leave_reclaim(&mut self, i: usize) {
        self.reclaims.leave(i);
    }

    /// Each store in join order is asked for the pages `n` more need
    /// (kv_pool.zig:391).
    fn reclaim_for(&mut self, n: usize) {
        let want = self.want(n);
        if self.available() >= want {
            return;
        }
        let mut release = Vec::new();
        let _ = self.reclaims.reclaim_releasing(want, &mut release);
        // a store names its pool pages; the pool gives them back after the call
        for id in release {
            self.release(id);
        }
    }

    /// The part of `l`'s promise it has not taken goes back
    /// (kv_pool.zig:400).
    pub fn unpromise(&mut self, l: &mut Lease) {
        self.enter();
        self.promised -= l.promised;
        l.promised = 0;
        // the promises owed for its retired pages, too
        retirement::forget(self, l);
        self.leave();
    }

    /// A free page from `l`'s promise, appended to its table
    /// (kv_pool.zig:409).
    ///
    /// # Errors
    /// [`PastReservation`] when the promise is spent.
    pub fn take(&mut self, l: &mut Lease) -> Result<u32, PastReservation> {
        self.enter();
        let out = self.take_inner(l);
        self.leave();
        out
    }

    fn take_inner(&mut self, l: &mut Lease) -> Result<u32, PastReservation> {
        if l.promised == 0 {
            return Err(PastReservation);
        }
        self.nfree -= 1;
        let id = self.free[self.nfree];
        self.ownership(id as usize, 1, 1);
        l.promised -= 1;
        self.promised -= 1;
        l.ids.push(id);
        Ok(id)
    }

    /// Pages a store's resume retained for this stream, at the head of its
    /// table (kv_pool.zig:424).
    pub fn adopt(&mut self, l: &mut Lease, ids: &[u32]) {
        self.enter();
        l.ids.extend_from_slice(ids);
        for id in ids {
            let (r, leased) = (self.refs[*id as usize], self.leased[*id as usize]);
            self.ownership(*id as usize, r, leased + 1);
        }
        self.leave();
    }

    /// The stream's page `i` swapped for the store's copy `id` of the same
    /// tokens (kv_pool.zig:435).
    pub fn share(&mut self, l: &mut Lease, i: usize, id: u32) {
        self.enter();
        let old = l.ids[i];
        if old == id {
            self.leave();
            return;
        }
        self.retain(id);
        let (r, leased) = (self.refs[id as usize], self.leased[id as usize]);
        self.ownership(id as usize, r, leased + 1);
        l.ids[i] = id;
        if old != retirement::NONE {
            self.unlease(old);
        }
        self.leave();
    }

    /// `l` covers `n` pages, taken from its promise, and the new entries reach
    /// `table`; a failure takes them back (kv_pool.zig:447).
    ///
    /// # Errors
    /// A spent promise or the table's write.
    pub fn cover(
        &mut self,
        l: &mut Lease,
        n: usize,
        table: Option<&mut dyn Table>,
    ) -> Result<(), CoverError> {
        self.enter();
        let out = self.cover_inner(l, n, table);
        self.leave();
        out
    }

    fn cover_inner(
        &mut self,
        l: &mut Lease,
        n: usize,
        table: Option<&mut dyn Table>,
    ) -> Result<(), CoverError> {
        let old = l.ids.len();
        let mut result = Ok(());
        while l.ids.len() < n {
            if let Err(e) = self.take(l) {
                result = Err(e.into());
                break;
            }
        }
        if result.is_ok()
            && let Some(t) = table
            && l.ids.len() > old
            && let Err(e) = t.write(&l.ids, old)
        {
            result = Err(CoverError::Table(e));
        }
        if result.is_err() {
            self.shrink(l, old);
        }
        result
    }

    /// \[`cover`\] for an empty table: n consecutive ids from a multiple of
    /// `step` when they are free, else as `cover` (kv_pool.zig:457).
    ///
    /// # Errors
    /// As \[`cover`\].
    pub fn cover_run(
        &mut self,
        l: &mut Lease,
        n: usize,
        step: usize,
        table: Option<&mut dyn Table>,
    ) -> Result<(), CoverError> {
        self.enter();
        let out = self.cover_run_inner(l, n, step, table);
        self.leave();
        out
    }

    fn cover_run_inner(
        &mut self,
        l: &mut Lease,
        n: usize,
        step: usize,
        table: Option<&mut dyn Table>,
    ) -> Result<(), CoverError> {
        if !l.ids.is_empty() || n == 0 || l.promised < n {
            return self.cover(l, n, table);
        }
        let Some(start) = self.find_aligned(n, step) else {
            return self.cover(l, n, table);
        };
        self.claim_at(l, start, n);
        for i in 0..n {
            l.ids.push(start + i as u32); // held as `take` holds a page
        }
        if let Some(t) = table
            && let Err(e) = t.write(&l.ids, 0)
        {
            self.shrink(l, 0);
            return Err(CoverError::Table(e));
        }
        Ok(())
    }

    /// `l`'s table back to `n` pages, the rest to its promise
    /// (kv_pool.zig:470).
    pub fn trim(&mut self, l: &mut Lease, n: usize) {
        self.enter();
        self.shrink(l, n);
        self.leave();
    }

    /// Pages past `n` go back to the promise (kv_pool.zig:477).
    fn shrink(&mut self, l: &mut Lease, n: usize) {
        while l.ids.len() > n {
            let id = l.ids.pop().expect("longer than n");
            if id == retirement::NONE {
                continue;
            }
            self.unlease(id);
            l.promised += 1;
            self.promised += 1;
        }
    }

    /// The first id of `k` consecutive free pages, highest first, or none
    /// (kv_pool.zig:488).
    pub fn find_run(&self, k: usize) -> Option<u32> {
        if k == 0 || k > self.refs.len() {
            return None;
        }
        let mut end = self.refs.len();
        while end >= k {
            let start = end - k;
            match (start..end).find(|i| self.refs[*i] != 0 || retirement::held(self, *i)) {
                Some(busy) => end = busy,
                None => return Some(start as u32),
            }
        }
        None
    }

    /// The highest first id of `k` free consecutive pages at a multiple of
    /// `step`, or none (kv_pool.zig:502).
    pub fn find_aligned(&self, k: usize, step: usize) -> Option<u32> {
        if k == 0 || k > self.refs.len() || step == 0 {
            return None;
        }
        let mut start = (self.refs.len() - k) / step * step;
        loop {
            if self.refs[start..start + k].iter().all(|r| *r == 0)
                && !retirement::any_held(self, start, k)
            {
                return Some(start as u32);
            }
            if start < step {
                return None;
            }
            start -= step;
        }
    }

    /// `k` consecutive pages from `l`'s promise, held as one run until
    /// releaseRun; none: no such run is free now (kv_pool.zig:512).
    pub fn claim_run(&mut self, l: &mut Lease, k: usize) -> Option<u32> {
        self.enter();
        let out = self.claim_run_inner(l, k);
        self.leave();
        out
    }

    fn claim_run_inner(&mut self, l: &mut Lease, k: usize) -> Option<u32> {
        if l.promised < k {
            return None;
        }
        let start = self.find_run(k)?;
        self.claim_at(l, start, k);
        Some(start)
    }

    /// Free pages `[start, start + k)` held by `l`, from its promise
    /// (kv_pool.zig:522).
    fn claim_at(&mut self, l: &mut Lease, start: u32, k: usize) {
        let mut n: usize = 0;
        for i in 0..self.nfree {
            let id = self.free[i];
            if id < start || id >= start + k as u32 {
                self.free[n] = id;
                n += 1;
            }
        }
        assert_eq!(n + k, self.nfree);
        self.nfree = n;
        for i in start as usize..start as usize + k {
            self.refs[i] = 1;
            // held as a lease holds its pages: never the store's to reclaim
            self.leased[i] = 1;
        }
        // every page in this free run gained its first lease and no other holder
        self.nleased += k;
        l.promised -= k;
        self.promised -= k;
    }

    /// A run claimed at `start` goes back to the free pages
    /// (kv_pool.zig:538).
    ///
    /// # Panics
    /// When a page is not a run's.
    pub fn release_run(&mut self, start: u32, k: usize) {
        self.enter();
        for id in start..start + k as u32 {
            if self.refs[id as usize] != 1 || self.leased[id as usize] != 1 {
                panic!("kv pool: run page {id} released while not a run's");
            }
            self.ownership(id as usize, 0, 0);
            retirement::free_or_pend(self, id);
        }
        self.leave();
    }

    pub fn enter(&mut self) {
        self.depth += 1;
    }

    pub fn leave(&mut self) {
        self.depth -= 1;
        if self.depth == 0 {
            self.publish_counts();
            if let Some(n) = &self.notify {
                n(self);
            }
        }
    }

    /// The stream ended: its promise and every page it holds go back
    /// (kv_pool.zig:558).
    pub fn finish(&mut self, l: &mut Lease) {
        self.enter();
        self.unpromise(l);
        for id in &l.ids {
            if *id != retirement::NONE {
                self.unlease(*id);
            }
        }
        l.ids.clear();
        *l = Lease::default();
        self.leave();
    }

    /// The tier's notice that `id` is free again.
    pub(crate) fn page_freed(&self, id: u32) {
        if let Some(f) = &self.freed {
            f(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_groups::Kind;

    fn layout() -> Layout {
        Layout {
            fixed_bytes: 0,
            token_bytes: 512,
            page_tokens: 8,
            snap_bytes: 0,
            run_bytes: 0,
            full_layers: 4,
            window: None,
        }
    }

    /// The layout's group, shape, page bytes and page counts
    /// (kv_pool.zig:30-60).
    #[test]
    fn the_layout_counts_its_groups_and_pages() {
        let l = layout();
        assert_eq!(
            l.group(),
            Group {
                kind: Kind::Full,
                row: 128,
                layers: 4
            }
        );
        assert_eq!(l.page_bytes(), 4096);
        assert_eq!(l.shape().page_rows, 8);
        assert!(!l.run_bytes_any());
        assert_eq!(l.pages(1), 1);
        assert_eq!(l.pages(8), 1);
        assert_eq!(l.pages(9), 2);
        assert_eq!(l.need(8, 8, 0), 2);
        // a state run takes whole pages
        let with_run = Layout {
            run_bytes: 4097,
            ..l
        };
        assert_eq!(with_run.run_pages(), 2);
        assert_eq!(with_run.need(0, 0, 0), 2);
        // rows from a full group
        let g = Group {
            kind: Kind::Full,
            row: 64,
            layers: 2,
        };
        assert_eq!(Layout::of_rows(g, 16, 100, 32).token_bytes, 128);
    }

    impl Layout {
        fn run_bytes_any(&self) -> bool {
            self.run_bytes > 0
        }
    }

    /// The split gives a family without slots all the cache as copies, and
    /// one with slots half its bytes in slots (at most 64).
    #[test]
    fn the_split_gives_slots_then_copies() {
        assert_eq!(
            split(1000, 0, None),
            Split {
                snaps: 0,
                copied: 1000
            }
        );
        // half the cache in slots: 1000 / 2 / 100 = 5
        assert_eq!(
            split(1000, 100, None),
            Split {
                snaps: 5,
                copied: 500
            }
        );
        // a named count wins, bounded by the cache
        assert_eq!(
            split(1000, 100, Some(7)),
            Split {
                snaps: 7,
                copied: 300
            }
        );
        assert_eq!(
            split(1000, 100, Some(100)),
            Split {
                snaps: 10,
                copied: 0
            }
        );
    }

    /// A simple pool plans its lanes and pages, holds a cache it leaves, and
    /// refuses no lanes or too many fixed ones (kv_pool.zig:127-156).
    #[test]
    fn the_plan_sizes_lanes_and_pages() {
        let l = layout();
        let b = Budget {
            room: 3 * 4096,
            lanes: 3,
            fixed: true,
            ..Budget::default()
        };
        let p = plan(&l, &b).unwrap();
        assert_eq!(p.lanes, 3);
        assert_eq!(p.pages, 3);
        assert_eq!(p.snaps, 0);
        assert!(holds(&l, &b));
        // no lanes is no stream
        assert_eq!(
            plan(&l, &Budget { lanes: 0, ..b }).err(),
            Some(Error::NoStream)
        );
        // one page cannot serve two extra lanes when fixed
        assert_eq!(
            plan(&l, &Budget { room: 4096, ..b }).err(),
            Some(Error::TooMany)
        );
        // without fixed, it serves fewer
        let fewer = plan(
            &l,
            &Budget {
                room: 4096,
                fixed: false,
                ..b
            },
        )
        .unwrap();
        assert_eq!(fewer.lanes, 2);
        // the engine's own share comes off first
        assert_eq!(
            plan(
                &l,
                &Budget {
                    room: 4096,
                    engine: 8192,
                    ..b
                }
            )
            .err(),
            Some(Error::NoStream)
        );
    }

    /// Holding a slot count reports the GiB only when asking it keeps all n
    /// (kv_pool.zig:159).
    #[test]
    fn holding_reports_the_gib_only_when_all_slots_keep() {
        let l = Layout {
            snap_bytes: 4096,
            ..layout()
        };
        let b = Budget {
            room: 1 << 30,
            lanes: 2,
            ..Budget::default()
        };
        let (gib, most) = holding(&l, &b, 2);
        assert_eq!(gib, Some(1));
        assert_eq!(most, 2);
    }

    /// A promise hands out the free pages low first, a take past it refuses,
    /// and a finish gives everything back (kv_pool.zig:409-565).
    #[test]
    fn a_promise_hands_out_pages_and_a_finish_gives_them_back() {
        let mut p = Pool::init(3, 4096);
        let mut l = Lease::default();
        assert_eq!(p.available(), 3);
        p.promise(&mut l, 2).unwrap();
        assert_eq!(p.available(), 1);
        // page 0 is taken first
        assert_eq!(p.take(&mut l).unwrap(), 0);
        assert_eq!(p.take(&mut l).unwrap(), 1);
        assert_eq!(p.take(&mut l), Err(PastReservation));
        p.finish(&mut l);
        assert_eq!(p.available(), 3);
        assert!(p.idle());
    }

    /// A hold takes pages for the store itself and a release gives them back
    /// (kv_pool.zig:367).
    #[test]
    fn a_store_hold_takes_and_releases() {
        let mut p = Pool::init(2, 4096);
        let mut ids = [0u32; 2];
        assert!(p.hold(&mut ids));
        assert_eq!(ids, [0, 1]);
        assert_eq!(p.holders(0), 1);
        assert_eq!(p.census().kept, 2);
        p.release(ids[0]);
        p.release(ids[1]);
        assert_eq!(p.available(), 2);
        assert!(!p.hold(&mut [0u32; 3]));
    }

    /// A retired page waits on its readers, then frees, its promise granted
    /// (kv_pool.zig:40-114).
    #[test]
    fn a_retired_page_settles_and_its_promise_is_granted() {
        let mut p = Pool::init(2, 4096);
        let mut l = Lease::default();
        p.promise(&mut l, 1).unwrap();
        let id = p.take(&mut l).unwrap();
        assert_eq!(id, 0);
        // the lease's page leaves mid-stream at forward token 5
        retirement::retire(&mut p, &mut l, 0, 5);
        assert_eq!(l.ids[0], retirement::NONE);
        assert!(retirement::held(&p, 0));
        assert_eq!(p.retired.pending, [0]);
        assert!(!p.idle());
        // the readers up to 5 are done: the page frees and the promise returns
        retirement::settle(&mut p, 5).unwrap();
        assert!(!retirement::held(&p, 0));
        assert_eq!(l.promised, 1);
        // the granted promise is outstanding until the lease is done
        assert!(!p.idle());
        p.finish(&mut l);
        assert!(p.idle());
        assert_eq!(p.available(), 2);
    }

    /// A run is claimed from a promise at the highest aligned start and given
    /// back whole (kv_pool.zig:488-546).
    #[test]
    fn a_run_is_claimed_aligned_and_released() {
        let mut p = Pool::init(4, 4096);
        let mut l = Lease::default();
        p.promise(&mut l, 2).unwrap();
        assert_eq!(p.find_run(2), Some(2));
        assert_eq!(p.find_aligned(2, 2), Some(2));
        let start = p.claim_run(&mut l, 2).unwrap();
        assert_eq!(start, 2);
        assert_eq!(p.holders(2), 1);
        assert_eq!(p.census().leased, 2);
        p.release_run(start, 2);
        assert_eq!(p.available(), 4);
        p.finish(&mut l);
    }
}
