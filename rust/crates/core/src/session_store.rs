//! The prompt-session store: RAM entries and its NVMe park.
//!
//! Port of `zig/src/sessions/store.zig` (579 lines) and the miss account of
//! `store_miss.zig`: the index side, the tier park/restore flow and the
//! pending job queue that `settle_all` drains in submission order.
//!
//! `Policy.async_io` is an *inline-deferred* queue (ADR-070/382/384): there is
//! no background tier thread yet, so `begin_restore`/`evict` only enqueue and
//! mark the entry busy (`Extra.job` carries the pending token) and the work
//! runs at `settle`, `settle_all` or is discarded (with base holds, marks and
//! mapped restore slots rolled back) by `deinit`. Async restore handles are
//! validated against their queued payload on `settle` and a clone shares the
//! token (first settle consumes it, later ones are `NotPending`). A discard
//! leaves a pending restore's slot empty with no reservation held; a failed
//! settle keeps the slot's reservation but truncates it to empty.

use crate::prompt_radix::{self, Handed, Key, KeepState, Kept, Plan, Query, Radix, RadixError, Retained, State};
use crate::session_disk::{OwnedBlob, NONE};
use crate::session_jobs::{JobState, Kind as JobKind, ParkTask, QueuedJob, RestoreTask, Task};
use crate::session_pool::Origin;
use crate::session_pagestore::PageStore;
use crate::session_prefix::{self as prefix, Digest, Index, Look};


/// A slot's bounded state (rings, carries, lookback, taps) as the family
/// snapshots it: opaque to the store.
///
/// Upstream: `store.zig:20  pub const Bounded` (a pointer and vtable; the
/// port's trait, its blobs owned as upstream allocates them).
pub trait Bounded {
    /// Its bytes.
    fn nbytes(&self) -> u64;
    /// Host copies of its pieces for a park, owned by the caller.
    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError>;
    /// Give its resources back.
    fn release(&mut self);
    /// For split-rank parking; physical residency may differ between ranks.
    fn logical_bytes(&self) -> Option<u64> {
        None
    }
}

/// Why a bounded state gave no blobs.
///
/// Upstream: the vtable's `anyerror`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundedError(pub String);

impl std::fmt::Display for BoundedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BoundedError {}

/// A RAM entry's bounded state shared by the store and a restored handle:
/// upstream's `Bounded` is a pointer+vtable the entry keeps across
/// `restoreRam` and `beginPark`; the port shares ownership through an
/// `Rc<RefCell<..>>` so a restored handle does not strip the entry's state.
pub type SharedBounded = std::rc::Rc<std::cell::RefCell<Box<dyn Bounded>>>;

/// A restored RAM entry's handle to the shared bounded state.
pub struct BoundedHandle {
    inner: SharedBounded,
}

impl Bounded for BoundedHandle {
    fn nbytes(&self) -> u64 {
        self.inner.borrow().nbytes()
    }
    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
        self.inner.borrow_mut().blobs()
    }
    fn release(&mut self) {
        self.inner.borrow_mut().release();
    }
    fn logical_bytes(&self) -> Option<u64> {
        self.inner.borrow().logical_bytes()
    }
}

/// One RAM entry's own state beside the prefix index's.
///
/// Upstream: `store.zig:50  pub const Extra` (its `*Job` is the job's id here,
/// since the jobs module is not ported yet).
pub struct Extra {
    /// RAM: the pool pages it holds, logical [0, npages).
    pub pages: Vec<u32>,
    pub bounded: Option<SharedBounded>,
    /// A file with this key is registered on the NVMe tier.
    pub file: bool,
    pub used: u64,
    pub origin: Option<Origin>,
    /// A newer entry of its chain was parked from RAM: writing this one again
    /// is redundant.
    pub covered_by: bool,
    pub kind: u32,
    /// An unsettled park or restore of it: the pending job's token. Also
    /// marks the entry busy so drop/forget/evict/trim do not remove or reuse
    /// its id while the job is queued.
    pub job: Option<u32>,
    pub older: u32,
    pub newer: u32,
}

impl Default for Extra {
    fn default() -> Self {
        Extra {
            pages: Vec::new(),
            bounded: None,
            file: false,
            used: 0,
            origin: None,
            covered_by: false,
            kind: 0,
            job: None,
            older: NONE,
            newer: NONE,
        }
    }
}


/// Why a `find` resumed no further (#3686); the reply maps the names onto the
/// shared prompt-cache reasons.
///
/// Upstream: `store_miss.zig:10  pub const Reason`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reason {
    /// Resumed as deep as any stored or removed path shares.
    #[default]
    None,
    /// Nothing stored shares the prompt.
    Cold,
    /// A stored path shares `shared` tokens, then the prompt parts from it.
    PromptChanged,
    /// A kept entry holds the whole prompt: a resume must leave a row to
    /// compute.
    EndsInside,
    /// The prompt extends a kept entry but nothing was kept between its end
    /// and `shared`.
    BetweenMarks,
    /// The deeper entry was removed for room (RAM or the NVMe budget).
    Evicted,
    /// The deeper entry's restore failed earlier and it was dropped (or its
    /// file could not be read).
    Expired,
    /// The deeper entry was never kept on its own: a newer entry covered it.
    NotKept,
}

/// A removed entry's identity; a later lookup recomputes its key over the
/// prompt to name it.
///
/// Upstream: `store_miss.zig:24  pub const Gone`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gone {
    pub pos: u64,
    pub key: Digest,
    pub reason: Reason,
}

/// The last `find`'s account: `shared` the deepest stored-or-removed shared
/// prefix, `resumed` the hit's pos.
///
/// Upstream: `store_miss.zig:29  pub const Miss`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Miss {
    pub reason: Reason,
    pub shared: u32,
    pub resumed: u32,
}

/// A pool refusal as the disk's error type (the store's shared one).
fn pool_error(e: crate::session_pool::Error) -> crate::session_disk::Error {
    crate::session_disk::Error::Io(std::io::Error::other(e))
}

/// A synchronous park settle refusal as the disk's error type (`evict`'s).
///
/// `evict` is an upstream-shaped API returning [`crate::session_disk::Error`],
/// so only its `Disk` arm is preserved exactly; any non-disk
/// [`TierRestoreError`] arm (a stale entry mark, a pool refusal, ...) has no
/// matching disk variant and is carried as an `Io` error with its name/text.
/// Callers needing the original variant use [`Store::settle_all`] or inspect
/// the job state.
fn settle_error_to_disk(e: TierRestoreError) -> crate::session_disk::Error {
    match e {
        TierRestoreError::Disk(d) => d,
        other => crate::session_disk::Error::Io(std::io::Error::other(other.to_string())),
    }
}

/// [`Store::drop`]'s refusal: an entry held by an unsettled tier job or the
/// pool's drop refusal.
#[derive(Debug)]
pub enum DropError {
    /// A pending park or restore holds the entry; settle or deinit first.
    Busy,
    /// The pool refused to release the entry's pages.
    Pool(crate::session_pool::Error),
}

impl std::fmt::Display for DropError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DropError::Busy => f.write_str("Busy"),
            DropError::Pool(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DropError {}

impl From<crate::session_pool::Error> for DropError {
    fn from(e: crate::session_pool::Error) -> Self {
        DropError::Pool(e)
    }
}

/// Maps a drop refusal onto the disk error `evict` returns.
fn drop_error_to_disk(e: DropError) -> crate::session_disk::Error {
    match e {
        DropError::Pool(e) => pool_error(e),
        DropError::Busy => crate::session_disk::Error::Io(std::io::Error::other("Busy")),
    }
}

/// How many removed entries a store remembers.
///
/// Upstream: `store.zig`'s `removed: [64]Gone`.
pub const REMOVED: usize = 64;

/// The tokens of recently planned shared cuts the store keeps hashed.
///
/// Upstream: `prompt_radix.zig:136  const SHARED_KEYS`.
const SHARED_KEYS: usize = 64;


/// Why a history read refused.
///
/// Upstream: `store.zig:201  historyOf`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryError {
    /// The output is not the entry's length.
    BadLength,
    /// A non-RAM entry's tokens are no longer in the index.
    NotInRam,
    /// The given prompt's prefix is not the entry.
    NotTheEntry,
}

impl std::fmt::Display for HistoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HistoryError::BadLength => "BadLength",
            HistoryError::NotInRam => "NotInRam",
            HistoryError::NotTheEntry => "NotTheEntry",
        })
    }
}

impl std::error::Error for HistoryError {}

/// Why a RAM entry was not saved.
///
/// Upstream: `store_ram.zig:10  save`'s error set.
#[derive(Debug)]
pub enum SaveError {
    /// No ids.
    EmptyEntry,
    /// The slot maps fewer pages than the ids need.
    SlotTooShort,
    /// The index refused the publication.
    Index(crate::session_prefix::Error),
    /// The tier trim or chat enforcement refused.
    Disk(crate::session_disk::Error),
}

impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SaveError::EmptyEntry => f.write_str("EmptyEntry"),
            SaveError::SlotTooShort => f.write_str("SlotTooShort"),
            SaveError::Index(e) => write!(f, "{e}"),
            SaveError::Disk(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SaveError {}

/// What a publication may have to put back.
#[derive(Clone, Copy)]
struct Prev {
    file: bool,
    used: u64,
    origin: Option<crate::session_pool::Origin>,
    covered_by: bool,
    kind: u32,
    older: u32,
    newer: u32,
}

/// Why a RAM entry did not restore.
///
/// Upstream: `store_ram.zig:69  restoreRam`'s error set.
#[derive(Debug)]
pub enum RestoreError {
    /// The entry is not in RAM.
    NotInRam,
    /// Its bounded state is gone.
    MissingBounded,
    /// The store has no page bytes.
    NoPages,
    /// The pool refused.
    Pool(crate::session_pool::Error),
    /// The page store refused.
    Pages(crate::session_pagestore::Error),
}

impl std::fmt::Display for RestoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RestoreError::NotInRam => f.write_str("NotInRam"),
            RestoreError::MissingBounded => f.write_str("MissingBounded"),
            RestoreError::NoPages => f.write_str("NoPages"),
            RestoreError::Pool(e) => write!(f, "{e}"),
            RestoreError::Pages(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RestoreError {}

/// Why a tier restore could not start or settle.
///
/// Upstream: `store.zig:217  pub fn beginRestore` and `:316  pub fn settle`
/// error sets.
#[derive(Debug)]
pub enum TierRestoreError {
    /// No NVMe tier is attached to the store.
    NoDisk,
    /// The entry has no file on the tier.
    NotOnDisk,
    /// The slot already maps pages.
    SlotNotEmpty,
    /// The store has no page bytes.
    NoPages,
    /// The pool refused.
    Pool(crate::session_pool::Error),
    /// The page store refused.
    Pages(crate::session_pagestore::Error),
    /// The tier refused a read or index update.
    Disk(crate::session_disk::Error),
    /// A deferred restore was already drained by `settle_all` or `deinit`.
    NotPending,
    /// The entry already has an unsettled tier job holding it.
    Busy,
    /// A pending job's entry id no longer names its live key/pos (stale or
    /// reused id); the job is rolled back without touching that entry.
    StaleEntry,
    /// An async restore handle's fields no longer match the queued payload
    /// (mutated handle, missing token under `async_io`, or another store's
    /// handle); the queued job is left untouched.
    HandleMismatch,
}

impl std::fmt::Display for TierRestoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TierRestoreError::NoDisk => f.write_str("NoDisk"),
            TierRestoreError::NotOnDisk => f.write_str("NotOnDisk"),
            TierRestoreError::SlotNotEmpty => f.write_str("SlotNotEmpty"),
            TierRestoreError::NoPages => f.write_str("NoPages"),
            TierRestoreError::Pool(e) => write!(f, "{e}"),
            TierRestoreError::Pages(e) => write!(f, "{e}"),
            TierRestoreError::Disk(e) => write!(f, "{e}"),
            TierRestoreError::NotPending => f.write_str("NotPending"),
            TierRestoreError::Busy => f.write_str("Busy"),
            TierRestoreError::StaleEntry => f.write_str("StaleEntry"),
            TierRestoreError::HandleMismatch => f.write_str("HandleMismatch"),
        }
    }
}

impl std::error::Error for TierRestoreError {}

/// Why a store entry could not be forgotten.
///
/// Upstream: `store.zig:402  pub fn forget` error set.
#[derive(Debug)]
pub enum ForgetError {
    /// A tier job holds the entry.
    Busy,
    /// The disk refused the removal.
    Disk(crate::session_disk::Error),
}

impl std::fmt::Display for ForgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForgetError::Busy => f.write_str("Busy"),
            ForgetError::Disk(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ForgetError {}

/// A started NVMe restore: the slot already maps the entry's pages, and
/// [`Store::settle`] reads the extents into it and returns the bounded blobs.
///
/// Upstream: the restore `Job` of `store.zig:217  pub fn beginRestore`.
///
/// With `Policy.async_io` on, `token` is the queued job's handle: the queued
/// [`RestoreTask`] owns the extents/lists, `settle` validates this handle's
/// `entry`/`slot`/`extents`/`lists` against that payload (mismatch refuses
/// with [`TierRestoreError::HandleMismatch`] and leaves the job queued) and
/// consumes the token; a clone shares the token and only the first `settle`
/// succeeds, later ones refuse with [`TierRestoreError::NotPending`].
///
/// With `async_io` off, `token` is zero: this handle itself carries the work
/// and `settle` runs its fields inline (mutating them changes the inline
/// restore; `entry`/`slot` are still checked before any mutation).
#[derive(Clone, Debug)]
pub struct RestoreJob {
    pub entry: u32,
    pub slot: u32,
    pub extents: Vec<crate::session_disk::Extent>,
    pub lists: Vec<Vec<u32>>,
    /// The pending queue token under `async_io`; zero for the inline restore.
    pub token: u32,
}

/// One submitted tier job waiting in `Store.pending` for its settle point.
///
/// Upstream: `Store.pending: std.ArrayList(*Job)` (`store.zig:110`) and the
/// `*Job` entries it holds.
pub struct PendingJob {
    /// Unique pending token (also the entry's `Extra.job` for a park).
    pub token: u32,
    /// The sendable owned job payload and shared state (no borrowed page
    /// store fields; ADR-413).
    pub job: QueuedJob,
}

impl From<crate::session_pool::Error> for RestoreError {
    fn from(e: crate::session_pool::Error) -> Self {
        RestoreError::Pool(e)
    }
}

impl From<crate::session_pagestore::Error> for RestoreError {
    fn from(e: crate::session_pagestore::Error) -> Self {
        RestoreError::Pages(e)
    }
}

/// What the paged tree may hold: pages and snapshots.
///
/// Upstream: `prompt_radix.zig:32  pub const Limits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub pages: usize,
    pub snaps: usize,
}

/// The exact page tier below a paged radix store.
///
/// Upstream: `prompt_radix.zig:122  disk: ?*prompt_page_disk.Tier` (the port's
/// tree lives in `tensorfold-lanes`, so the store names only the hooks it
/// calls into; ADR-074).
pub trait PageDisk {
    /// A native adapter hydrates before entering the store's prompt path.
    fn external_restore(&self) -> bool;
    /// Restores the longest checked cut for `q` into the tree.
    fn restore(&self, store: &mut Store<'_>, q: &Query<'_>);
    /// A kept page-edge state may be staged for write-behind.
    fn kept(&self, store: &mut Store<'_>, q: &Query<'_>, node: u32);
    /// Memory pressure abandons pinned staging (upstream `Tier::pressure`).
    fn pressure(&self, store: &mut Store<'_>);
    /// Closes the tier (upstream `Tier::close`).
    fn close(&self, store: &mut Store<'_>);
    /// The disk tier's counts line after a prompt pass
    /// (`prompt_radix_bookkeeping.zig:18`), when the tier keeps counts.
    fn report_line(&self) -> Option<String> {
        None
    }
}

/// The prompt-session store: RAM entries and their NVMe park.
///
/// Upstream: `store.zig:94  pub const Store` (the disk, runner and pending
/// jobs follow; this is the index side).
pub struct Store<'a> {
    pub pool: crate::session_pool::Pool<'a>,
    /// The NVMe tier, when the store parks.
    pub disk: Option<crate::session_disk::Disk<'a>>,
    /// The tier runner (inline under ADR-070).
    pub runner: Option<crate::session_jobs::Runner>,
    /// The family tensors' bytes, when the store holds pages.
    pub pages: Option<Box<dyn PageStore>>,
    pub index: Index<Extra>,
    pub policy: Policy,
    pub clock: u64,
    pub bounded_total: u64,
    /// RAM entries, least recently used first.
    pub oldest: u32,
    pub newest: u32,
    pub ram_count: u32,
    /// Submitted tier jobs awaiting their settle point (upstream `pending`).
    pub pending: Vec<PendingJob>,
    /// The next pending job token (never zero).
    next_job: u32,
    /// Reused digest blocks.
    pub scratch: Vec<Digest>,
    pub stats: Stats,
    /// Entries removed lately, oldest overwritten: a later `find` names them
    /// instead of `prompt_changed`.
    pub removed: [Gone; REMOVED],
    pub removed_next: u8,
    /// The last `find`'s miss account; a request attaches it to its reply.
    pub last: Miss,
    /// The cache rules the paged tree obeys.
    pub rules: crate::prompt_rules::Rules,
    /// What the tree may hold.
    pub limits: Limits,
    /// No checkpoint at all (pure full attention): any matched page edge
    /// resumes.
    pub page_only: bool,
    /// Checkpoints inside a page (C4).
    pub tails: bool,
    /// The paged radix tree, when the store keeps prompt states (ADR-074).
    pub tree: Option<Box<dyn Radix>>,
    /// The family's KV pool as the tree's page owner, when it has one: the
    /// store's own pool book otherwise.
    pub radix_pages: Option<Box<dyn prompt_radix::Pages>>,
    /// The tokens of recently planned shared cuts, hashed (at most
    /// `SHARED_KEYS`).
    pub shared_keys: Vec<u64>,
    /// The exact page tier attached below the radix tree, when one is
    /// (upstream `prompt_radix.zig:122  disk`).
    pub page_disk: Option<std::rc::Rc<dyn PageDisk>>,
}

impl<'a> Store<'a> {
    /// An empty store over `pool`.
    ///
    /// Upstream: `store.zig:119  pub fn init`.
    pub fn new(pool: crate::session_pool::Pool<'a>, policy: Policy) -> Store<'a> {
        let page = pool.book.page;
        Store {
            pool,
            disk: None,
            runner: None,
            pages: None,
            index: Index::new(page),
            policy,
            clock: 0,
            bounded_total: 0,
            oldest: NONE,
            newest: NONE,
            ram_count: 0,
            pending: Vec::new(),
            next_job: 1,
            scratch: Vec::new(),
            stats: Stats::default(),
            removed: [Gone::default(); REMOVED],
            removed_next: 0,
            last: Miss::default(),
            rules: crate::prompt_rules::Rules::default(),
            limits: Limits::default(),
            page_only: false,
            tails: false,
            tree: None,
            radix_pages: None,
            shared_keys: Vec::new(),
            page_disk: None,
        }
    }

    /// The store drives `tree`'s states (ADR-074).
    #[must_use]
    pub fn with_radix(mut self, tree: Box<dyn Radix>) -> Store<'a> {
        self.tree = Some(tree);
        self
    }

    /// The tree's pages are `pages` (a family's KV pool) rather than this
    /// store's own pool book.
    #[must_use]
    pub fn with_radix_pages(mut self, pages: Box<dyn prompt_radix::Pages>) -> Store<'a> {
        self.radix_pages = Some(pages);
        self
    }

    /// The disk closed and the tree's states and pages given back.
    ///
    /// Upstream: `prompt_radix.zig:206  pub fn deinit`.
    pub fn deinit(&mut self) {
        // Upstream waits on every submitted job before freeing its payload;
        // inline-deferred jobs have not run yet, so discard them and roll back
        // their entry marks and base holds instead.
        self.cleanup_pending();
        if let Some(d) = self.page_disk.take() {
            d.close(self);
        }
        if let Some(mut t) = self.tree.take() {
            let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
            t.deinit(at.get());
        }
        // Upstream `store.zig:141-145`: release every live entry's bounded
        // state, then drop its pool pages (upstream ignores drop refusal here;
        // the store is going away).
        for entry in &mut self.index.entries {
            if !entry.live {
                continue;
            }
            let bounded = entry.extra.bounded.take();
            let pages = std::mem::take(&mut entry.extra.pages);
            if let Some(b) = bounded {
                let mut g = b.borrow_mut();
                g.release();
            }
            if !pages.is_empty() {
                let _ = self.pool.book.drop(&pages);
            }
        }
        if let Some(r) = self.runner.take() {
            r.deinit();
        }
        if let Some(d) = self.disk.take() {
            d.close();
        }
    }

    /// Discards every queued job without running its I/O, releasing base
    /// holds and entry marks and resetting pending restores' mapped slots
    /// (`store.zig:133  pub fn deinit`).
    fn cleanup_pending(&mut self) {
        for mut pending in std::mem::take(&mut self.pending) {
            let token = pending.token;
            let entry = pending.job.entry;
            let base_hold = pending.job.take_base_hold();
            match pending.job.task.as_ref() {
                Some(Task::Park(task)) => {
                    self.release_base_hold_record(base_hold);
                    self.clear_job_mark(task.entry, task.key, task.pos, token);
                }
                Some(Task::Restore(task)) => {
                    self.release_base_hold_record(base_hold);
                    // a discarded restore leaves an empty slot with no stale
                    // origin and no reservation held
                    let released = {
                        let crate::session_pool::Pool { slots, book, .. } = &mut self.pool;
                        match slots.get_mut(task.slot as usize) {
                            Some(slot) => slot.release_all(book),
                            None => Ok(0),
                        }
                    };
                    if let Err(e) = released {
                        crate::prompt_cache_note::note(format_args!(
                            "discarding pending restore slot {} failed: {e}",
                            task.slot
                        ));
                    }
                    self.clear_job_mark(task.entry, task.key, task.pos, token);
                }
                None => {
                    self.release_base_hold_record(base_hold);
                    // an invariant-broken pending job still clears its own
                    // mark so the entry cannot stay busy forever
                    self.clear_token_mark_any(entry, token);
                }
            }
        }
    }

    /// Holds the exact disk record `id` while a queued park writes a delta on
    /// it; false if the record is not live.
    fn hold_base_record(&mut self, id: u32) -> bool {
        if let Some(d) = self.disk.as_mut()
            && let Some(rec) = d.recs.get_mut(id as usize)
            && rec.live
        {
            rec.refs += 1;
            true
        } else {
            false
        }
    }

    /// Lets a queued park's delta-base hold go by exact record id (never by
    /// re-looking up a key that could have moved to another record). The held
    /// record is live and pinned by its `refs > 0`, so releasing by id is
    /// exact even if a task digest was corrupted.
    fn release_base_hold_record(&mut self, id: Option<u32>) {
        if let Some(id) = id
            && let Some(d) = self.disk.as_mut()
            && let Some(rec) = d.recs.get_mut(id as usize)
            && rec.live
            && rec.refs > 0
        {
            rec.refs -= 1;
        }
    }

    /// Whether `entry` is live and still names `key` at `pos`.
    fn entry_matches(&self, entry: u32, key: Digest, pos: u64) -> bool {
        self.index
            .entries
            .get(entry as usize)
            .is_some_and(|e| e.live && e.key == key && e.pos == pos)
    }

    /// Clears the pending mark `token` if `entry` is still the live entry
    /// `key`/`pos` carries; otherwise leaves a reused id alone.
    fn clear_job_mark(&mut self, entry: u32, key: Digest, pos: u64, token: u32) {
        if token == 0 {
            return;
        }
        if let Some(e) = self.index.entries.get_mut(entry as usize)
            && e.live
            && e.key == key
            && e.pos == pos
            && e.extra.job == Some(token)
        {
            e.extra.job = None;
        }
    }

    /// Clears `token` from `entry` without an identity check. Only used when
    /// a pending job's own payload is invariant-broken: tokens are unique to a
    /// pending job, so a matching mark is this job's and must not strand.
    fn clear_token_mark_any(&mut self, entry: u32, token: u32) {
        if token == 0 {
            return;
        }
        if let Some(e) = self.index.entries.get_mut(entry as usize)
            && e.live
            && e.extra.job == Some(token)
        {
            e.extra.job = None;
        }
    }

    /// Truncates a restore's slot to empty and clears its origin; the slot's
    /// reservation stays. Errors from the pool propagate.
    fn truncate_restore_slot(&mut self, slot: u32) -> Result<(), crate::session_pool::Error> {
        let crate::session_pool::Pool { slots, book, .. } = &mut self.pool;
        if let Some(slot) = slots.get_mut(slot as usize) {
            slot.origin = None;
            slot.truncate(book, 0)?;
        }
        Ok(())
    }

    /// Queues an owned job and returns its token.
    fn enqueue_job(&mut self, job: QueuedJob) -> u32 {
        let token = self.next_job;
        self.next_job = self.next_job.wrapping_add(1);
        if self.next_job == 0 {
            self.next_job = 1;
        }
        self.pending.push(PendingJob { token, job });
        token
    }

    /// Removes the pending job with `token`, if it is still queued.
    fn take_pending(&mut self, token: u32) -> Option<PendingJob> {
        self.pending
            .iter()
            .position(|p| p.token == token)
            .map(|i| self.pending.remove(i))
    }

    /// The store over `disk`, parking there through the inline runner
    /// (ADR-070).
    #[must_use]
    pub fn with_tier(mut self, disk: crate::session_disk::Disk<'a>) -> Store<'a> {
        self.disk = Some(disk);
        self.runner = Some(crate::session_jobs::Runner::init());
        self
    }

    /// Whether anything can be kept: page room and (unless page-only)
    /// snapshot room.
    ///
    /// Upstream: `prompt_radix.zig:224  pub fn on`.
    pub fn on(&self) -> bool {
        self.limits.pages > 0 && (self.page_only || self.limits.snaps > 0)
    }

    /// The store's page bytes (the family tensors a RAM entry shares).
    #[must_use]
    pub fn with_pages(mut self, pages: Box<dyn PageStore>) -> Store<'a> {
        self.pages = Some(pages);
        self
    }

    /// The chained page digests of `ids`.
    ///
    /// Upstream: `store.zig:151  pub fn digests`.
    pub fn digests(&mut self, tag: u32, ids: &[i32]) -> &[Digest] {
        let page = self.pool.book.page;
        let n = ids.len() / page as usize;
        self.scratch.resize(n, [0; 16]);
        prefix::chain(tag, ids, page, &mut self.scratch);
        &self.scratch
    }

    /// Links an entry newest in the RAM LRU.
    ///
    /// Upstream: `store.zig:172  pub fn link`.
    pub fn link(&mut self, id: u32) {
        let newest = self.newest;
        {
            let x = &mut self.index.entries[id as usize].extra;
            x.older = newest;
            x.newer = NONE;
        }
        if newest != NONE {
            self.index.entries[newest as usize].extra.newer = id;
        } else {
            self.oldest = id;
        }
        self.newest = id;
    }

    /// Takes an entry out of the RAM LRU.
    ///
    /// Upstream: `store.zig:180  fn unlink`.
    pub fn unlink(&mut self, id: u32) {
        let (older, newer) = {
            let x = &self.index.entries[id as usize].extra;
            (x.older, x.newer)
        };
        if older != NONE {
            self.index.entries[older as usize].extra.newer = newer;
        } else {
            self.oldest = newer;
        }
        if newer != NONE {
            self.index.entries[newer as usize].extra.older = older;
        } else {
            self.newest = older;
        }
    }

    /// Marks an entry used now, moving a RAM one to the newest slot.
    ///
    /// Upstream: `store.zig:186  pub fn touch`.
    pub fn touch(&mut self, id: u32) {
        self.clock += 1;
        let ram = {
            let e = &mut self.index.entries[id as usize];
            e.extra.used = self.clock;
            e.ram
        };
        if ram {
            self.unlink(id);
            self.link(id);
        }
    }

    /// The longest stored entry (RAM or NVMe) whose ids strictly prefix the
    /// prompt, with the same tag; the miss account is kept either way.
    ///
    /// Upstream: `store.zig:163  pub fn find`.
    pub fn find(&mut self, tag: u32, prompt: &[i32]) -> Option<Hit> {
        let d = self.digests(tag, prompt).to_vec();
        let l = self.index.look(tag, prompt, &d, crate::session_prefix::Tier::Any);
        let m = self.miss_of(tag, prompt, &d, l);
        self.last = m;
        let id = l.best?;
        let e = self.index.entry(id);
        Some(Hit { id, ram: e.ram, pos: e.pos })
    }

    /// A RAM entry lets go of its pages and bounded state; it stays indexed
    /// if a file holds it.
    ///
    /// Upstream: `store.zig:381  pub fn leaveRam`.
    ///
    /// # Errors
    /// The pool's drop refusal.
    pub fn leave_ram(&mut self, id: u32) -> Result<(), crate::session_pool::Error> {
        if !self.index.entry(id).ram {
            return Ok(());
        }
        let (pos, key) = {
            let e = self.index.entry(id);
            (e.pos, e.key)
        };
        let pages = std::mem::take(&mut self.index.entries[id as usize].extra.pages);
        if let Err(e) = self.pool.book.drop(&pages) {
            self.index.entries[id as usize].extra.pages = pages;
            return Err(e);
        }
        if let Some(b) = self.index.entries[id as usize].extra.bounded.take() {
            let mut g = b.borrow_mut();
            self.bounded_total -= g.nbytes();
            g.release();
        }
        self.unlink(id);
        self.ram_count -= 1;
        self.index
            .set_ram(id, false, None)
            .expect("the entry is indexed");
        if !self.index.entry(id).extra.file {
            self.note(pos, key, Reason::Evicted);
            self.index.remove(id);
        }
        Ok(())
    }

    /// Forgets an entry whose file failed to restore: the disk file is removed
    /// (a delta's base stays if a newer file depends on it) and a non-RAM entry
    /// leaves the index as expired.
    ///
    /// Upstream: `store.zig:402  pub fn forget`.
    ///
    /// # Errors
    /// [`ForgetError::Busy`] when a job holds it, or [`ForgetError::Disk`].
    pub fn forget(&mut self, id: u32) -> Result<(), ForgetError> {
        let (pos, key, ram, file, busy) = {
            let e = self.index.entry(id);
            (e.pos, e.key, e.ram, e.extra.file, e.extra.job.is_some())
        };
        if busy {
            return Err(ForgetError::Busy);
        }
        if file && self.disk.is_some() {
            if let Some(d) = self.disk.as_mut() {
                d.stats.bad += 1;
                match d.remove(key) {
                    Ok(()) | Err(crate::session_disk::Error::HasDependents) => {}
                    Err(e) => return Err(ForgetError::Disk(e)),
                }
            }
            self.index.entries[id as usize].extra.file = false;
        }
        if !ram {
            self.note(pos, key, Reason::Expired);
            self.index.remove(id);
        }
        Ok(())
    }

    /// Drops an entry from RAM without writing it. An entry held by an
    /// unsettled park or restore refuses with [`DropError::Busy`] (like
    /// `forget` and no-op `evict`), so its id cannot be removed or reused
    /// under a pending job.
    ///
    /// Upstream: `store.zig:418  pub fn drop`.
    ///
    /// # Errors
    /// [`DropError::Busy`] when a tier job holds the entry, or
    /// [`DropError::Pool`] when the pool refuses.
    pub fn drop(&mut self, id: u32) -> Result<(), DropError> {
        if self
            .index
            .entries
            .get(id as usize)
            .is_some_and(|e| e.live && e.extra.job.is_some())
        {
            return Err(DropError::Busy);
        }
        self.leave_ram(id)?;
        self.stats.drops += 1;
        Ok(())
    }

    /// Files the NVMe budget deleted leave the index (a RAM entry with that
    /// key stays, unwritten again).
    ///
    /// Upstream: `store.zig:455  fn trimDisk`.
    ///
    /// # Errors
    /// The disk's refusal.
    pub fn trim_disk(&mut self) -> Result<(), crate::session_disk::Error> {
        let Some(d) = self.disk.as_mut() else {
            return Ok(());
        };
        let mut gone: Vec<Digest> = Vec::new();
        d.trim(&mut gone)?;
        for k in gone {
            let Some(id) = self.index.lookup(&k) else {
                continue;
            };
            let (pos, key) = {
                let e = self.index.entry(id);
                (e.pos, e.key)
            };
            self.index.entries[id as usize].extra.file = false;
            if !self.index.entries[id as usize].ram {
                self.note(pos, key, Reason::Evicted);
                self.index.remove(id);
            }
        }
        Ok(())
    }

    /// A RAM entry published from a slot: the index entry made RAM with the
    /// slot's pages, the bounded state taken, the LRU and counters updated; a
    /// duplicate releases the bounded state instead. This slice stops before
    /// the RAM trim and the chat enforcement.
    ///
    /// Upstream: `store_ram.zig:10  pub fn save`.
    ///
    /// # Errors
    /// [`SaveError`].
    pub fn save(
        &mut self,
        slot: u32,
        mut bounded: Box<dyn Bounded>,
        ids: &[i32],
        tag: u32,
        kind: u32,
    ) -> Result<Option<u32>, SaveError> {
        if ids.is_empty() {
            return Err(SaveError::EmptyEntry);
        }
        let need = crate::session_pool::pages_for(ids.len() as u64, self.pool.book.page);
        if self.pool.slots[slot as usize].len < need {
            return Err(SaveError::SlotTooShort);
        }
        let d = self.digests(tag, ids).to_vec();
        let ins = self.index.insert(tag, ids, &d, false, Extra { kind, ..Extra::default() });
        let id = ins.id;
        let nbytes = bounded.nbytes();
        if self.index.entry(id).ram {
            bounded.release();
            self.touch(id);
            self.stats.dups += 1;
            return Ok(None);
        }
        let prev = {
            let x = &self.index.entries[id as usize].extra;
            Prev { file: x.file, used: x.used, origin: x.origin, covered_by: x.covered_by, kind: x.kind, older: x.older, newer: x.newer }
        };
        let shared: SharedBounded = std::rc::Rc::new(std::cell::RefCell::new(bounded));
        match self.publish(id, slot, shared, ids, kind, need, nbytes) {
            Ok(()) => {
                // Upstream `store_ram.zig:43-64`: a trim or enforce refusal
                // after publication rolls the publication back and returns
                // the first refusal.
                let policy = self
                    .trim_ram(id)
                    .map_err(SaveError::Disk)
                    .and_then(|()| self.enforce().map(|_| ()).map_err(SaveError::Disk));
                if let Err(e) = policy {
                    self.rollback_save(id, ins.new, prev, nbytes);
                    return Err(e);
                }
                Ok(Some(id))
            }
            Err(e) => {
                self.rollback_save(id, ins.new, prev, nbytes);
                Err(e)
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "mirrors the publication's inputs")]
    fn publish(
        &mut self,
        id: u32,
        slot: u32,
        bounded: SharedBounded,
        ids: &[i32],
        kind: u32,
        need: u32,
        nbytes: u64,
    ) -> Result<(), SaveError> {
        let page = self.pool.book.page;
        let pages: Vec<u32> = self.pool.slots[slot as usize].mapped()[..need as usize].to_vec();
        self.index.set_ram(id, true, Some(ids)).map_err(SaveError::Index)?;
        self.pool.book.share(&pages);
        let origin = self.pool.slots[slot as usize]
            .origin
            .map(|o| crate::session_pool::Origin { key: o.key, pages: o.pages.min((ids.len() / page as usize) as u32) });
        {
            let e = &mut self.index.entries[id as usize].extra;
            e.pages = pages;
            e.bounded = Some(bounded);
            e.kind = kind;
            if let Some(o) = origin {
                e.origin = Some(o);
            }
        }
        self.bounded_total += nbytes;
        self.ram_count += 1;
        self.link(id);
        self.touch(id);
        self.stats.saves += 1;
        Ok(())
    }

    /// Undoes a publication that failed after it began.
    ///
    /// Upstream's post-publication `errdefer` leaves the caller owning the
    /// bounded state. Rust's `save` takes ownership, so the publication's
    /// bounded copy is detached and released here instead of leaked.
    fn rollback_save(&mut self, id: u32, new: bool, prev: Prev, nbytes: u64) {
        let key = self.index.entry(id).key;
        let detached = {
            let e = &mut self.index.entries[id as usize].extra;
            let b = e.bounded.take();
            if !new {
                e.file = true;
            }
            b
        };
        if let Some(b) = detached {
            let mut g = b.borrow_mut();
            g.release();
        }
        self.bounded_total -= nbytes;
        let _ = self.leave_ram(id);
        if !new {
            let filed = match &self.disk {
                Some(d) => d.by_key.contains_key(&key),
                None => prev.file,
            };
            {
                let e = &mut self.index.entries[id as usize].extra;
                e.file = filed;
                e.used = prev.used;
                e.origin = prev.origin;
                e.covered_by = prev.covered_by;
                e.kind = prev.kind;
                e.older = prev.older;
                e.newer = prev.newer;
            }
            if prev.file && !filed {
                let (pos, key) = {
                    let e = self.index.entry(id);
                    (e.pos, e.key)
                };
                self.note(pos, key, Reason::Expired);
                self.index.remove(id);
            }
        }
        self.stats.saves -= 1;
    }

    /// A RAM entry into an empty slot: full pages shared, the partial last
    /// page copied; returns its bounded state.
    ///
    /// Upstream: `store_ram.zig:69  pub fn restoreRam` (its slot pointer is
    /// the slot's id here, since the slots live in the store's own pool).
    ///
    /// # Errors
    /// [`RestoreError`].
    pub fn restore_ram(&mut self, id: u32, slot: u32) -> Result<Box<dyn Bounded>, RestoreError> {
        let (pos, ram_pages, origin) = {
            let e = self.index.entry(id);
            if !e.ram {
                return Err(RestoreError::NotInRam);
            }
            (e.pos, e.extra.pages.clone(), e.extra.origin)
        };
        let page = self.pool.book.page;
        let full = (pos / u64::from(page)) as usize;
        {
            let pool = &mut self.pool;
            let pages = self.pages.as_mut().ok_or(RestoreError::NoPages)?;
            pool.slots[slot as usize].adopt(&mut pool.book, &ram_pages[..full])?;
            if pos % u64::from(page) != 0 {
                let src = ram_pages[full];
                // Upstream `store_ram.zig:73,78` errdefers: a take/copy/push
                // failure returns the temporary page and releases the adopted
                // slot pages (truncating it empty) before the refusal.
                let dst = match pool.book.take_at(full as u32) {
                    Ok(dst) => dst,
                    Err(e) => {
                        let _ = pool.slots[slot as usize].release_all(&mut pool.book);
                        return Err(RestoreError::Pool(e));
                    }
                };
                for (fi, f) in pool.layout.families.iter().enumerate() {
                    if f.split && !pool.book.owns(src) {
                        continue;
                    }
                    if let Err(e) = pages.copy_page(
                        fi as u32,
                        pool.book.family_page(*f, src),
                        pool.book.family_page(*f, dst),
                    ) {
                        let _ = pool.book.drop(&[dst]);
                        let _ = pool.slots[slot as usize].release_all(&mut pool.book);
                        return Err(RestoreError::Pages(e));
                    }
                }
                if let Err(e) = pool.slots[slot as usize].push(&mut pool.book, dst) {
                    let _ = pool.book.drop(&[dst]);
                    let _ = pool.slots[slot as usize].release_all(&mut pool.book);
                    return Err(RestoreError::Pool(e));
                }
            }
            if let Some(o) = origin {
                pool.slots[slot as usize].origin =
                    Some(crate::session_pool::Origin { key: o.key, pages: o.pages.min(full as u32) });
            }
        }
        let bounded = self.index.entries[id as usize]
            .extra
            .bounded
            .as_ref()
            .cloned()
            .ok_or(RestoreError::MissingBounded)?;
        self.touch(id);
        self.stats.hits_ram += 1;
        Ok(Box::new(BoundedHandle { inner: bounded }))
    }

    /// Starts an NVMe restore into an empty slot: the slot's pages are mapped
    /// now and [`Store::settle`] fills them. Settle before the slot runs.
    ///
    /// With `Policy.async_io` on, the restore job is queued in `pending` (its
    /// token marks the entry busy and is the returned handle's `token`), and
    /// waits for [`Store::settle`] or [`Store::settle_all`]; with it off, the
    /// returned [`RestoreJob`] carries the work inline.
    ///
    /// The page store is required before any mapping: a store without pages
    /// refuses with [`TierRestoreError::NoPages`] and leaves the slot empty.
    ///
    /// Upstream: `store.zig:217  pub fn beginRestore`.
    ///
    /// # Errors
    /// [`TierRestoreError`] when no disk is attached, the entry has no file,
    /// the entry is busy, the slot is not empty, the store has no page store,
    /// or the extent list or pool refuses. Every refusal happens before the
    /// slot is mapped.
    pub fn begin_restore(&mut self, id: u32, slot: u32) -> Result<RestoreJob, TierRestoreError> {
        let (pos, key, file, busy) = match self.index.entries.get(id as usize) {
            Some(e) if e.live => (e.pos, e.key, e.extra.file, e.extra.job.is_some()),
            _ => return Err(TierRestoreError::NotOnDisk),
        };
        let d = self.disk.as_ref().ok_or(TierRestoreError::NoDisk)?;
        if !file {
            return Err(TierRestoreError::NotOnDisk);
        }
        if busy {
            return Err(TierRestoreError::Busy);
        }
        if self.pool.slots[slot as usize].len != 0 {
            return Err(TierRestoreError::SlotNotEmpty);
        }
        if self.pages.is_none() {
            return Err(TierRestoreError::NoPages);
        }
        let extents = d.extents(key).map_err(TierRestoreError::Disk)?;
        self.pool.slots[slot as usize]
            .ensure(&mut self.pool.book, pos)
            .map_err(TierRestoreError::Pool)?;
        let np = crate::session_pool::pages_for(pos, self.pool.book.page);
        let pages = self.pool.slots[slot as usize].mapped()[..np as usize].to_vec();
        let lists = self.family_lists(&pages, 0, false);
        let mut restore = RestoreJob {
            entry: id,
            slot,
            extents,
            lists,
            token: 0,
        };
        if self.policy.async_io {
            let task = RestoreTask {
                entry: id,
                slot,
                key,
                pos,
                extents: restore.extents.clone(),
                lists: restore.lists.clone(),
            };
            let job = QueuedJob {
                state: JobState::new(),
                kind: JobKind::Restore,
                entry: id,
                slot,
                task: Some(Task::Restore(task)),
                ..QueuedJob::default()
            };
            let token = self.enqueue_job(job);
            if let Some(e) = self.index.entries.get_mut(id as usize) {
                e.extra.job = Some(token);
            }
            restore.token = token;
        }
        Ok(restore)
    }

    /// Settles a restore at the plan's point: reads each extent into the
    /// slot's pages, returns the last file's blobs, updates origin/LRU/counters;
    /// on failure truncates the slot to empty (clearing its origin) and keeps
    /// its reservation, and clears the entry's pending mark.
    ///
    /// A queued restore (`token` non-zero under `Policy.async_io`) must match
    /// the queued payload field for field (`entry`, `slot`, `extents`,
    /// `lists`); a mutated/missing token handle refuses with
    /// [`TierRestoreError::HandleMismatch`] and leaves the queued job pending.
    /// A matching handle is removed from `pending` and run here; one already
    /// drained by `settle_all`/`deinit` (including a clone's second settle)
    /// refuses with [`TierRestoreError::NotPending`]. With `async_io` off the
    /// carried fields are the inline work (token zero).
    ///
    /// Upstream: `store.zig:316  pub fn settle`.
    ///
    /// # Errors
    /// [`TierRestoreError`] from the disk, page store, missing tier/pages, a
    /// stale entry id, a mismatched/stale queued handle, or a slot-truncate
    /// pool refusal.
    pub fn settle(
        &mut self,
        job: RestoreJob,
    ) -> Result<Option<crate::session_disk::Restored>, TierRestoreError> {
        if job.token != 0 {
            let index = self
                .pending
                .iter()
                .position(|p| p.token == job.token && p.job.kind == JobKind::Restore)
                .ok_or(TierRestoreError::NotPending)?;
            let matches = match self.pending[index].job.task.as_ref() {
                Some(Task::Restore(task)) => {
                    task.entry == job.entry
                        && task.slot == job.slot
                        && task.extents == job.extents
                        && task.lists == job.lists
                }
                _ => false,
            };
            if !matches {
                return Err(TierRestoreError::HandleMismatch);
            }
            let pending = self.pending.remove(index);
            return self.settle_restore_job(pending.job, pending.token);
        }
        if self.policy.async_io {
            // every async restore has a token; a zeroed handle would bypass
            // the queued payload and leave it to settle twice
            return Err(TierRestoreError::HandleMismatch);
        }
        if job.slot as usize >= self.pool.slots.len() {
            return Err(TierRestoreError::StaleEntry);
        }
        let Some((key, pos)) = self
            .index
            .entries
            .get(job.entry as usize)
            .filter(|e| e.live)
            .map(|e| (e.key, e.pos))
        else {
            let cleaned = self.truncate_restore_slot(job.slot);
            return match cleaned {
                Ok(()) => Err(TierRestoreError::StaleEntry),
                Err(e) => Err(TierRestoreError::Pool(e)),
            };
        };
        let task = RestoreTask {
            entry: job.entry,
            slot: job.slot,
            key,
            pos,
            extents: job.extents,
            lists: job.lists,
        };
        let job = QueuedJob {
            state: JobState::new(),
            kind: JobKind::Restore,
            entry: task.entry,
            slot: task.slot,
            task: Some(Task::Restore(task)),
            ..QueuedJob::default()
        };
        self.settle_restore_job(job, 0)
    }

    /// Runs and settles one restore job (owned payload already taken out of
    /// `pending`). On any failure the slot is truncated back to empty (origin
    /// cleared) while its reservation stays, the pending mark is cleared and a
    /// truncate pool error is propagated instead of being dropped. A stale
    /// entry id never mutates index or stats.
    ///
    /// Upstream: `store.zig:347  settle`'s restore arm and `jobs.zig:69  restore`.
    fn settle_restore_job(
        &mut self,
        mut job: QueuedJob,
        token: u32,
    ) -> Result<Option<crate::session_disk::Restored>, TierRestoreError> {
        let (entry, slot, key, pos, empty) = match job.task.as_ref() {
            Some(Task::Restore(task)) => {
                (task.entry, task.slot, task.key, task.pos, task.extents.is_empty())
            }
            _ => {
                // invariant-broken pending job: still release its slot and mark
                let cleaned = self.truncate_restore_slot(job.slot);
                self.clear_token_mark_any(job.entry, token);
                return match cleaned {
                    Ok(()) => Err(TierRestoreError::Disk(crate::session_disk::Error::BadHeader)),
                    Err(e) => Err(TierRestoreError::Pool(e)),
                };
            }
        };
        let identity = self.entry_matches(entry, key, pos);
        let mark_ok = token == 0
            || self
                .index
                .entries
                .get(entry as usize)
                .is_some_and(|e| e.extra.job == Some(token));
        if !identity || !mark_ok || slot as usize >= self.pool.slots.len() {
            // stale/reused entry id or mismatched mark: do not mutate index or
            // stats, but still free the mapped slot and clear our own token
            // mark (a reused id with another job's token is not touched)
            let cleaned = self.truncate_restore_slot(slot);
            self.clear_token_mark_any(entry, token);
            return match cleaned {
                Ok(()) => Err(TierRestoreError::StaleEntry),
                Err(e) => Err(TierRestoreError::Pool(e)),
            };
        }
        if empty {
            let cleaned = self.truncate_restore_slot(slot);
            self.clear_job_mark(entry, key, pos, token);
            return match cleaned {
                Ok(()) => Err(TierRestoreError::Disk(crate::session_disk::Error::BadHeader)),
                Err(e) => Err(TierRestoreError::Pool(e)),
            };
        }
        let outcome = {
            let Store {
                pool, disk, pages, ..
            } = self;
            match (disk.as_mut(), pages.as_deref_mut()) {
                (Some(d), Some(store)) => Some(job.run_task(
                    d,
                    store,
                    pool.layout.families,
                    pool.book.page,
                    pool.book.world,
                    pool.book.rank,
                )),
                _ => None,
            }
        };
        let failure = match outcome {
            Some(Ok(())) => None,
            Some(Err(e)) => Some(TierRestoreError::Disk(e)),
            None if self.disk.is_none() => Some(TierRestoreError::NoDisk),
            None => Some(TierRestoreError::NoPages),
        };
        if let Some(primary) = failure {
            let cleaned = self.truncate_restore_slot(slot);
            self.clear_job_mark(entry, key, pos, token);
            if let Err(e) = cleaned {
                crate::prompt_cache_note::note(format_args!(
                    "restore failure rollback of slot {slot} failed: {e} (primary: {primary})"
                ));
                return Err(TierRestoreError::Pool(e));
            }
            return Err(primary);
        }
        // verify the entry id still names the live key/pos before any
        // index/stat/origin mutation
        if !self.entry_matches(entry, key, pos) {
            let cleaned = self.truncate_restore_slot(slot);
            self.clear_token_mark_any(entry, token);
            return match cleaned {
                Ok(()) => Err(TierRestoreError::StaleEntry),
                Err(e) => Err(TierRestoreError::Pool(e)),
            };
        }
        let (key_now, pos_now) = {
            let e = self.index.entry(entry);
            (e.key, e.pos)
        };
        if let Some(d) = self.disk.as_mut() {
            d.touch(key_now);
        }
        self.touch(entry);
        let page = self.pool.book.page;
        self.pool.slots[slot as usize].origin = Some(crate::session_pool::Origin {
            key: key_now,
            pages: (pos_now / u64::from(page)) as u32,
        });
        self.stats.hits_disk += 1;
        self.stats.restore_ns += job.state.elapsed_ns();
        self.clear_job_mark(entry, key, pos, token);
        Ok(job.restored.take())
    }

    /// Settles every pending tier job in submission order, running each
    /// deferred job's I/O inline at this point and discarding a settled
    /// restore's blobs (as upstream's `settleAll` does). The first failure
    /// stops the drain, leaves later queued jobs pending, and returns its
    /// error after the failed job's rollback has run.
    ///
    /// Upstream: `store.zig:367  pub fn settleAll`.
    ///
    /// # Errors
    /// The first failed pending job's refusal.
    pub fn settle_all(&mut self) -> Result<(), TierRestoreError> {
        while !self.pending.is_empty() {
            let pending = self.pending.remove(0);
            match pending.job.kind {
                JobKind::Park => self.settle_park_job(pending.job, pending.token)?,
                JobKind::Restore => {
                    let _ = self.settle_restore_job(pending.job, pending.token)?;
                }
            }
        }
        Ok(())
    }

    /// Settles a queued park job by its pending token, running the same
    /// identity/mark validation as [`Store::settle_all`]. A zero, unknown,
    /// already-settled or restore token refuses with
    /// [`TierRestoreError::NotPending`] and leaves other pending jobs alone.
    ///
    /// # Errors
    /// [`TierRestoreError`] from the park job's disk/page store work or its
    /// pending-handle checks.
    pub fn settle_park(&mut self, token: u32) -> Result<(), TierRestoreError> {
        if token == 0 {
            return Err(TierRestoreError::NotPending);
        }
        let index = self
            .pending
            .iter()
            .position(|p| p.token == token && p.job.kind == JobKind::Park)
            .ok_or(TierRestoreError::NotPending)?;
        let pending = self.pending.remove(index);
        self.settle_park_job(pending.job, pending.token)
    }

    /// A chat is live while a slot maps its leaf's first page.
    ///
    /// Upstream: `store.zig:477  fn idleLeaf`.
    fn idle_leaf(&self, id: u32) -> bool {
        let e = self.index.entry(id);
        e.extra.job.is_none()
            && self.index.is_leaf(id)
            && (e.extra.pages.is_empty()
                || self.pool.book.slot_refs[e.extra.pages[0] as usize] == 0)
    }

    /// Rebuilds NVMe entries on restart (single rank); split tiers use
    /// `reconcileSplit` with rank agreement.
    ///
    /// Upstream: `store.zig:542  pub fn reconcile`.
    ///
    /// # Errors
    /// The disk's refusal, a delta without its base, or a base whose anchor
    /// node is gone.
    pub fn reconcile(&mut self) -> Result<u32, crate::session_disk::Error> {
        let Some(d) = self.disk.as_mut() else {
            return Ok(0);
        };
        if d.opts.world > 1 {
            return Err(crate::session_disk::Error::Io(std::io::Error::other(
                "SplitReconcileRequiresPeer",
            )));
        }
        let mut found: Vec<crate::session_disk::Found> = Vec::new();
        d.scan(&mut found)?;
        for f in &found {
            let mut anchor: u32 = NONE;
            if f.head.has_base() {
                let b = self
                    .index
                    .lookup(&f.head.base)
                    .ok_or(crate::session_disk::Error::NoBase)?;
                anchor = self
                    .index
                    .node_at(b, f.head.first_page)
                    .ok_or(crate::session_disk::Error::BadChain)?;
            }
            let r = self.index.insert_from(
                f.head.tag,
                anchor,
                &f.ids,
                Extra { file: true, kind: f.head.kind, ..Extra::default() },
            );
            self.clock += 1;
            self.index.entries[r.id as usize].extra.used = self.clock;
        }
        Ok(found.len() as u32)
    }

    /// Evicts LRU idle chats past the residency budget (the leaf parked,
    /// unshared older turns dropped); returns how many.
    ///
    /// Upstream: `store.zig:482  pub fn enforce`.
    ///
    /// # Errors
    /// The pool's or the disk's refusal.
    pub fn enforce(&mut self) -> Result<u32, crate::session_disk::Error> {
        let pol = self.policy;
        if pol.chats.is_none() && pol.resident_bytes.is_none() {
            return Ok(0);
        }
        let mut chats: Vec<(u32, u64)> = Vec::new();
        let mut members: Vec<u32> = Vec::new();
        let mut id = self.oldest;
        while id != NONE {
            if self.idle_leaf(id) {
                members.clear();
                let recency = self.index.members(id, &mut members, |x| x.used);
                chats.push((id, recency));
            }
            id = self.index.entry(id).extra.newer;
        }
        chats.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut idle: u32 = chats.len() as u32;
        let mut gone: u32 = 0;
        for (leaf, _) in chats {
            let over_n = pol.chats.is_some_and(|limit| idle > limit);
            let over_b = pol
                .resident_bytes
                .is_some_and(|limit| self.pool.book.entry_only_bytes(&self.pool.layout) > limit);
            if !over_n && !over_b {
                break;
            }
            if !self.index.entry(leaf).ram || !self.idle_leaf(leaf) {
                continue;
            }
            members.clear();
            let _ = self.index.members(leaf, &mut members, |x| x.used);
            self.evict(leaf)?;
            // deepest first: a member more RAM entries extend than this chat's
            // leaf is a branch point, as is all above
            let own: u32 = u32::from(self.index.entry(leaf).ram);
            for m in &members {
                if self.index.entry(*m).extra.job.is_some() {
                    continue;
                }
                if self.index.extensions(*m) > own {
                    break;
                }
                if pol.park_prefixes {
                    self.evict(*m)?;
                } else {
                    self.drop(*m).map_err(drop_error_to_disk)?;
                }
            }
            idle -= 1;
            gone += 1;
            self.stats.chat_evictions += 1;
        }
        Ok(gone)
    }

    /// Idle resident chats and the pool bytes held by entries alone.
    ///
    /// Upstream: `store.zig:570  pub fn resident`.
    pub fn resident(&self) -> (u32, u64) {
        let mut n: u32 = 0;
        let mut id = self.oldest;
        while id != NONE {
            if self.idle_leaf(id) {
                n += 1;
            }
            id = self.index.entry(id).extra.newer;
        }
        (n, self.pool.book.entry_only_bytes(&self.pool.layout))
    }

    /// Per family: family-tensor pages of logical [first, len(pages))
    /// (`owned_only`: this rank's of split families).
    ///
    /// Upstream: `store.zig:239  fn familyLists`.
    fn family_lists(&self, pages: &[u32], first: u32, owned_only: bool) -> Vec<Vec<u32>> {
        let mut out = Vec::with_capacity(self.pool.layout.families.len());
        for f in self.pool.layout.families {
            let w = self.pool.book.world;
            let sharded = f.split && w > 1 && owned_only;
            let mut l = Vec::new();
            let mut k = first;
            if sharded {
                k = first + (self.pool.book.rank + w - first % w) % w;
            }
            while k < pages.len() as u32 {
                l.push(self.pool.book.family_page(*f, pages[k as usize]));
                k += if sharded { w } else { 1 };
            }
            out.push(l);
        }
        out
    }

    /// Lets go of a RAM entry: dropped when covered, parked if the tier takes
    /// it, else dropped.
    ///
    /// With `Policy.async_io` off the park is settled inline; `evict`'s error
    /// type is the disk's, so a settle refusal keeps its `Disk` variant
    /// exactly and wraps any non-disk [`TierRestoreError`] arm as an `Io`
    /// error with the same text (see [`settle_error_to_disk`]).
    ///
    /// Upstream: `store.zig:424  pub fn evict`.
    ///
    /// # Errors
    /// The pool's or the disk's refusal.
    pub fn evict(&mut self, id: u32) -> Result<(), crate::session_disk::Error> {
        let (pos, key, busy, covered) = {
            let e = self.index.entry(id);
            (
                e.pos,
                e.key,
                e.extra.job.is_some(),
                e.extra.covered_by || self.index.covered(id, crate::session_prefix::Tier::Any),
            )
        };
        if busy {
            return Ok(());
        }
        if self.policy.skip_covered && covered {
            self.drop(id).map_err(drop_error_to_disk)?;
            self.note(pos, key, Reason::NotKept);
            self.stats.covered_drops += 1;
            return Ok(());
        }
        if let Some(d) = &self.disk
            && d.accepts(pos)
        {
            if let Some(token) = self.begin_park(id)? {
                if !self.policy.async_io {
                    let pending = self.take_pending(token).ok_or_else(|| {
                        crate::session_disk::Error::Io(std::io::Error::other(
                            "pending park job missing",
                        ))
                    })?;
                    self.settle_park_job(pending.job, token)
                        .map_err(settle_error_to_disk)?;
                }
            }
            return Ok(());
        }
        self.drop(id).map_err(drop_error_to_disk)
    }

    /// Builds a RAM entry's owned park task and queues it, marking the entry
    /// busy with the job's token (null when a file already holds the key and
    /// the entry just leaves RAM).
    ///
    /// Upstream: `store.zig:272  pub fn beginPark`.
    ///
    /// # Errors
    /// The disk's or the bounded state's refusal while gathering the payload.
    pub fn begin_park(&mut self, id: u32) -> Result<Option<u32>, crate::session_disk::Error> {
        let page = self.pool.book.page;
        let (pos, key, tag, kind, origin, ram, busy, file) = {
            let e = self.index.entry(id);
            (
                e.pos,
                e.key,
                e.tag,
                e.extra.kind,
                e.extra.origin,
                e.ram,
                e.extra.job.is_some(),
                e.extra.file,
            )
        };
        if !ram || busy {
            return Err(crate::session_disk::Error::NotParkable);
        }
        // Already filed and on disk: no write and no park counted; the entry
        // just leaves RAM (upstream `store.zig:276-279`).
        if file && self.disk.as_ref().is_some_and(|d| d.get(key).is_some()) {
            self.leave_ram(id).map_err(pool_error)?;
            return Ok(None);
        }
        // Split-rank parking requires a logical charge, even before the delta
        // base lookup or any job allocation (upstream `store.zig:280`).
        if self.disk.as_ref().is_some_and(|d| d.opts.world > 1) {
            let missing = match self.index.entries[id as usize].extra.bounded.as_ref() {
                Some(b) => b.borrow().logical_bytes().is_none(),
                None => true,
            };
            if missing {
                return Err(crate::session_disk::Error::MissingLogicalCharge);
            }
        }
        let mut ids = vec![0i32; pos as usize];
        self.index
            .ids_of(id, &mut ids)
            .map_err(|_| crate::session_disk::Error::BadHeader)?;
        let npages = crate::session_pool::pages_for(pos, page);
        // the delta base: the origin's file, or its nearest ancestor that starts
        // before the pages this entry leads with, under max_chain
        let mut base: Option<Digest> = None;
        let mut base_rec: Option<u32> = None;
        let mut first: u32 = 0;
        if self.policy.delta
            && let Some(o) = origin
            && o.pages > 0
            && let Some(d) = self.disk.as_ref()
        {
            let mut r = d.by_key.get(&o.key).copied();
            while let Some(rid) = r {
                let rec = &d.recs[rid as usize];
                if !rec.live {
                    r = None;
                    break;
                }
                if rec.first_page < o.pages {
                    break;
                }
                r = if rec.base == crate::session_disk::NONE {
                    None
                } else {
                    Some(rec.base)
                };
            }
            if let Some(rid) = r {
                let rec = &d.recs[rid as usize];
                if rec.depth < d.opts.max_chain {
                    base = Some(rec.key);
                    base_rec = Some(rid);
                    first = o.pages;
                }
            }
        }
        let lists = {
            let pages = self.index.entries[id as usize].extra.pages.clone();
            self.family_lists(&pages, first, true)
        };
        let blobs = match self.index.entries[id as usize].extra.bounded.as_ref() {
            Some(b) => b
                .borrow_mut()
                .blobs()
                .map_err(|e| crate::session_disk::Error::Io(std::io::Error::other(e.to_string())))?,
            None => Vec::new(),
        };
        let measure = match self.index.entries[id as usize].extra.bounded.as_ref() {
            Some(b) => {
                let g = b.borrow();
                g.logical_bytes().unwrap_or_else(|| g.nbytes())
            }
            None => 0,
        };
        let fence = {
            let pages = self.pages.as_mut().ok_or_else(|| {
                crate::session_disk::Error::Io(std::io::Error::other("no page store"))
            })?;
            pages
                .fence()
                .map_err(|e| crate::session_disk::Error::Io(std::io::Error::other(e)))?
        };
        let base_hold = match base_rec {
            Some(rid) => {
                if !self.hold_base_record(rid) {
                    return Err(crate::session_disk::Error::NoBase);
                }
                Some(rid)
            }
            None => None,
        };
        let task = ParkTask {
            entry: id,
            key,
            base,
            base_hold,
            tag,
            kind,
            page,
            pos,
            first_page: first,
            npages,
            ids,
            lists,
            blobs,
            fence,
            measure,
        };
        let job = QueuedJob {
            state: JobState::new(),
            kind: JobKind::Park,
            entry: id,
            task: Some(Task::Park(task)),
            base_hold,
            ..QueuedJob::default()
        };
        let token = self.enqueue_job(job);
        if let Some(e) = self.index.entries.get_mut(id as usize) {
            e.extra.job = Some(token);
        }
        Ok(Some(token))
    }

    /// Runs and settles one park job (owned payload already taken out of
    /// `pending`): its file written and registered, the entry marked filed,
    /// stats updated, covered members marked, the entry out of RAM and the
    /// disk trimmed. The entry's identity (`live`, `key`, `pos`, RAM) and mark
    /// are validated before any I/O or mutation; on any path (including a
    /// task-mismatch or stale-entry refusal) the exact held base record is
    /// released once and the job's own mark is cleared, so nothing strands.
    /// On a write/register failure the entry stays in RAM for retry.
    ///
    /// Upstream: `store.zig:327  settle`'s park arm.
    fn settle_park_job(
        &mut self,
        mut job: QueuedJob,
        token: u32,
    ) -> Result<(), TierRestoreError> {
        // release the exact held base record even when the task payload is
        // invariant-broken
        let base_hold = job.take_base_hold();
        let (entry, key, pos, base) = match job.task.as_ref() {
            Some(Task::Park(task)) => (task.entry, task.key, task.pos, task.base),
            _ => {
                self.release_base_hold_record(base_hold);
                self.clear_token_mark_any(job.entry, token);
                return Err(TierRestoreError::Disk(crate::session_disk::Error::BadHeader));
            }
        };
        let valid = self.index.entries.get(entry as usize).is_some_and(|e| {
            e.live && e.key == key && e.pos == pos && e.ram && e.extra.job == Some(token)
        });
        if !valid {
            self.release_base_hold_record(base_hold);
            // clear only our own token mark; a reused id carrying another
            // job's token is left alone, and a corrupted key/pos cannot
            // strand ours
            self.clear_token_mark_any(entry, token);
            return Err(TierRestoreError::StaleEntry);
        }
        let outcome = {
            let Store {
                pool, disk, pages, ..
            } = self;
            match (disk.as_mut(), pages.as_deref_mut()) {
                (Some(d), Some(store)) => job.run_task(
                    d,
                    store,
                    pool.layout.families,
                    pool.book.page,
                    pool.book.world,
                    pool.book.rank,
                ),
                (None, _) => Err(crate::session_disk::Error::Io(std::io::Error::other(
                    "no disk",
                ))),
                (_, None) => Err(crate::session_disk::Error::Io(std::io::Error::other(
                    "no page store",
                ))),
            }
        };
        // the delta base hold goes before register adds the dependent's ref
        self.release_base_hold_record(base_hold);
        self.clear_job_mark(entry, key, pos, token);
        outcome.map_err(TierRestoreError::Disk)?;
        let registered = {
            let Store {
                pool, disk, pages, ..
            } = self;
            match (disk.as_mut(), pages.as_deref_mut(), job.task.as_ref()) {
                (Some(d), Some(store), Some(Task::Park(task))) => {
                    task.register(d, job.size, store, pool.layout.families)
                }
                (None, ..) => Err(crate::session_disk::Error::Io(std::io::Error::other(
                    "no disk",
                ))),
                (_, None, _) => Err(crate::session_disk::Error::Io(std::io::Error::other(
                    "no page store",
                ))),
                _ => Err(crate::session_disk::Error::BadHeader),
            }
        };
        registered.map_err(TierRestoreError::Disk)?;
        if !self.entry_matches(entry, key, pos) {
            return Err(TierRestoreError::StaleEntry);
        }
        if let Some(e) = self.index.entries.get_mut(entry as usize) {
            e.extra.file = true;
        }
        self.stats.parks += 1;
        if base.is_some() {
            self.stats.delta_parks += 1;
        }
        self.stats.park_ns += job.state.elapsed_ns();
        if self.policy.skip_covered {
            let mut members = Vec::new();
            let _ = self.index.members(entry, &mut members, |x| x.used);
            for o in members {
                if let Some(e) = self.index.entries.get_mut(o as usize) {
                    e.extra.covered_by = true;
                }
            }
        }
        self.leave_ram(entry)
            .map_err(|e| TierRestoreError::Disk(pool_error(e)))?;
        self.trim_disk().map_err(TierRestoreError::Disk)?;
        Ok(())
    }

    /// Evicts least recently used RAM entries past the bounded-state budget.
    ///
    /// Upstream: `store.zig:445  pub fn trimRam`.
    ///
    /// # Errors
    /// The pool's or the disk's refusal.
    pub fn trim_ram(&mut self, keep: u32) -> Result<(), crate::session_disk::Error> {
        let mut id = self.oldest;
        while self.bounded_total > self.policy.ram_bytes && self.ram_count > 1 && id != NONE {
            let next = self.index.entry(id).extra.newer;
            if id != keep && self.index.entry(id).extra.job.is_none() {
                self.evict(id)?;
            }
            id = next;
        }
        Ok(())
    }

    /// RAM entries to let go of (coldest first, never `keep`) so `need` pages
    /// are free: true when they are or would be.
    ///
    /// Upstream: `store.zig:521  pub fn planSpill`.
    pub fn plan_spill(&self, need: u32, keep: &[u32], out: &mut Vec<u32>) -> bool {
        out.clear();
        let mut avail = self.pool.book.available();
        if avail >= need {
            return true;
        }
        // the holders left a page after the planned releases
        let mut left: std::collections::HashMap<u32, u16> = std::collections::HashMap::new();
        let mut id = self.oldest;
        while id != NONE && avail < need {
            let e = self.index.entry(id);
            if !keep.contains(&id) && e.extra.job.is_none() {
                out.push(id);
                for pg in &e.extra.pages {
                    let holders = left
                        .entry(*pg)
                        .or_insert_with(|| self.pool.book.refs[*pg as usize]);
                    *holders -= 1;
                    if *holders == 0 {
                        // split: a page of the scarcer residue may count for
                        // less; the final check decides
                        avail += 1;
                    }
                }
            }
            id = e.extra.newer;
        }
        avail >= need
    }

    /// A restored entry's ids (pos long): RAM from the index, else `given`,
    /// the prompt's prefix, checked.
    ///
    /// Upstream: `store.zig:201  pub fn historyOf`.
    ///
    /// # Errors
    /// [`Error::BadLength`], [`Error::NotInRam`] or [`Error::NotTheEntry`].
    pub fn history_of(
        &mut self,
        id: u32,
        given: Option<&[i32]>,
        out: &mut [i32],
    ) -> Result<(), HistoryError> {
        let (pos, ram, tag, key) = {
            let e = self.index.entry(id);
            (e.pos, e.ram, e.tag, e.key)
        };
        if out.len() as u64 != pos {
            return Err(HistoryError::BadLength);
        }
        if ram {
            return self.index.ids_of(id, out).map_err(|_| HistoryError::BadLength);
        }
        // an NVMe entry's tokens left the index with its RAM: only the prompt
        // still holds them
        let ids = given.ok_or(HistoryError::NotInRam)?;
        if ids.len() < pos as usize {
            return Err(HistoryError::BadLength);
        }
        let pos = pos as usize;
        let page = self.pool.book.page as usize;
        let full = pos / page;
        let d = self.digests(tag, &ids[..pos]).to_vec();
        let node = if full == 0 { prefix::root(tag) } else { d[full - 1] };
        if prefix::entry_key(&node, pos as u64, &ids[full * page..pos]) != key {
            return Err(HistoryError::NotTheEntry);
        }
        out.copy_from_slice(&ids[..pos]);
        Ok(())
    }

    /// Tokens a resume leaves past its state: the lookahead it read, and at
    /// least one to prefill.
    ///
    /// Upstream: `prompt_radix.zig:202  fn past`.
    fn past(&self) -> u32 {
        self.rules.lookahead.max(1)
    }

    /// Where `q` may resume: a page edge on its chunk schedule (the tree's
    /// walks take it).
    ///
    /// Upstream: `prompt_radix.zig:197  fn resumable`.
    fn resumable<'q>(&'q self, q: &'q Query<'_>) -> impl Fn(u32) -> bool + 'q {
        let rules = self.cuts();
        move |at| prompt_radix::usable(rules, q, at)
    }

    /// Where a pass from `from` keeps states: the history, then min_gap apart
    /// the stable prefix, blocks, last page.
    ///
    /// Upstream: `prompt_radix.zig:438  pub fn marks`.
    pub fn marks(
        &self,
        q: &Query<'_>,
        from: u32,
        history_len: u32,
        shared: &[u32],
        previous: &[u32],
    ) -> Vec<u32> {
        let prompt = q.key;
        if prompt.len() < self.rules.min_prompt as usize || prompt.len() < 2 {
            return Vec::new();
        }
        let mut out: Vec<u32> = Vec::new();
        let mut want: Vec<u32> = vec![history_len];
        if !previous.is_empty() {
            let stable = previous
                .iter()
                .zip(prompt)
                .position(|(a, b)| a != b)
                .unwrap_or(previous.len().min(prompt.len())) as u32;
            if stable > 0 && stable < history_len && stable >= history_len / 2 {
                want.push(stable);
            }
        }
        want.extend_from_slice(shared);
        if self.rules.tail && prompt.len() > self.past() as usize {
            want.push(prompt.len() as u32 - self.past());
        }
        for (k, w) in want.iter().enumerate() {
            // its chunk start on a page edge (any row with tails)
            let Some(m) = prompt_radix::mark_at(self.cuts(), q, *w) else { continue };
            if m <= from || m >= prompt.len() as u32 || m + self.rules.lookahead > prompt.len() as u32 {
                continue;
            }
            if k > 0 {
                // the history's mark always; the others only away from it, each other and the resume point
                if m - from < self.rules.min_gap {
                    continue;
                }
                let near = out
                    .iter()
                    .any(|o| (*o).max(m) - (*o).min(m) < self.rules.min_gap);
                if near {
                    continue;
                }
            }
            if !out.contains(&m) {
                out.push(m);
            }
        }
        out.sort_unstable();
        out
    }

    /// The ids a keep at `at` adds that a plan knows before the keep.
    ///
    /// Upstream: `prompt_radix.zig:427  s.decl.planIds` and `s.tailIds`.
    fn planned_ids(&mut self, at: u32) -> usize {
        let tail = self.tail_ids(at);
        let mut book = pages_at(&mut self.radix_pages, &mut self.pool);
        match self.tree.as_ref() {
            Some(t) => t.plan_ids(at, book.get()) + tail,
            None => tail,
        }
    }

    /// The marks whose state the limits can hold (a new list); the rest are
    /// refused now.
    ///
    /// Upstream: `prompt_radix.zig:422  fn fitting`.
    pub fn fitting(&mut self, q: &Query<'_>, marks: &[u32]) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for &m in marks {
            let ids = (m / self.rules.page) as usize * self.per() + self.planned_ids(m);
            if ids <= self.limits.pages && (self.page_only || self.limits.snaps > 0) {
                out.push(m);
            } else {
                if let Some(t) = self.tree.as_mut() {
                    t.note_refused();
                }
                self.refused(q, m);
                crate::prompt_cache_note::note(format_args!(
                    "kept nothing at {m} tokens: {ids} pages pass the limit of {}",
                    self.limits.pages
                ));
            }
        }
        out
    }

    /// Room for every state the pass keeps, made before it: the snapshots and
    /// the new pages of its last mark.
    ///
    /// Upstream: `prompt_radix.zig:382  fn reserve`.
    fn reserve(&mut self, q: &Query<'_>, from: Option<u32>, marks: &[u32]) {
        let prompt = q.key;
        let Some(&last) = marks.last() else { return };
        let mut parts_ids: usize = 0; // each mark's parts and tail, as far as they are known before the keep
        let mut entries: usize = 0;
        for &m in marks {
            parts_ids += self.planned_ids(m);
            entries += usize::from(!self.page_only || self.adds_tail(m));
        }
        loop {
            let (path_ids, held, snaps) = {
                let t = self.tree.as_ref().unwrap();
                let have = t.have(q.key_of((last + self.rules.lookahead) as usize)) as u32;
                ((last / self.rules.page - have) as usize * t.per(), t.held_pages(), t.snaps())
            };
            let new = path_ids + parts_ids;
            if held + new <= self.limits.pages && snaps + entries <= self.limits.snaps {
                return;
            }
            if !self.evict_one(q.key_of(prompt.len()), from) {
                return;
            }
        }
    }

    /// The shared cuts this pass keeps noted: their states serve other
    /// conversations too.
    ///
    /// Upstream: `prompt_radix.zig:414  fn noteShared`.
    fn note_shared(&mut self, key: Key<'_>) {
        let k = prompt_radix::shared_key(&key);
        if self.shared_keys.contains(&k) {
            return;
        }
        if self.shared_keys.len() == SHARED_KEYS {
            self.shared_keys.remove(0);
        }
        self.shared_keys.push(k);
    }

    /// The state's snapshot and parts restored into `owner`.
    ///
    /// Upstream: `prompt_radix.zig:346  fn restore`.
    fn restore(&mut self, owner: *mut core::ffi::c_void, f: State) -> Result<(), RadixError> {
        match self.tree.as_mut() {
            Some(t) => t.restore(f, owner),
            None => Ok(()),
        }
    }

    /// The state's path adopted and its retained parts and copies handed out.
    ///
    /// Upstream: `prompt_radix.zig:293  fn hand`.
    fn hand(&mut self, f: State, adopt: &mut Vec<u32>) -> Result<Handed, RadixError> {
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        match self.tree.as_mut() {
            Some(t) => t.hand(f, adopt, at.get()),
            None => Ok(Handed::default()),
        }
    }

    /// The state resumed, or its failed restore dropped.
    ///
    /// Upstream: `prompt_radix.zig:365  pub fn resumed`.
    fn resumed(&mut self, f: State, prompt: &[u32], ok: bool) {
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        if let Some(t) = self.tree.as_mut() {
            t.resume(f, prompt, ok, at.get());
        }
    }

    /// The deepest state `q` resumes into `owner`, its pages into `adopt` (held
    /// once more); plans marks.
    ///
    /// Upstream: `prompt_radix.zig:257  pub fn begin`.
    ///
    /// # Errors
    /// The hand-out's refusal ([`RadixError`]).
    pub fn begin(
        &mut self,
        q: &Query<'_>,
        history_len: u32,
        shared: &[u32],
        owner: *mut core::ffi::c_void,
        adopt: &mut Vec<u32>,
    ) -> Result<Plan, RadixError> {
        let prompt = q.key;
        if !self.on() {
            return Ok(Plan::default());
        }
        if !prompt_radix::keyed(q) {
            // a key that does not name the prompt's rows one word each reuses and keeps nothing
            if let Some(t) = self.tree.as_mut() {
                t.note_miss();
            }
            crate::prompt_cache_note::note(format_args!(
                "a key of {} words for a prompt of {}: nothing reused or kept",
                q.key.len(),
                q.prompt_len
            ));
            return Ok(Plan::default());
        }
        if let Some(d) = self.page_disk.clone()
            && !d.external_restore()
        {
            d.restore(self, q);
        }
        if self.page_only {
            return self.begin_pages(q, history_len, shared, owner, adopt);
        }
        let found = self.find_prompt(q);
        let from = found.map_or(0, |f| f.at);
        let account = self.diagnose(q, from);
        if found.is_none() {
            if let Some(t) = self.tree.as_mut() {
                t.note_miss();
            }
        }
        let planned = match found {
            Some(f) => {
                let last: Vec<u32> = self.tree.as_ref().unwrap().entry_last(f).to_vec();
                self.marks(q, from, history_len, shared, &last)
            }
            None => self.marks(q, from, history_len, shared, &[]),
        };
        let marks = self.fitting(q, &planned);
        for &w in shared {
            // the shared cuts this pass keeps: their states serve other conversations too
            let Some(cut) = prompt_radix::mark_at(self.cuts(), q, w) else { continue };
            if marks.contains(&cut) {
                let key = q.key_of((cut + self.rules.lookahead) as usize);
                self.note_shared(key);
            }
        }
        self.reserve(q, found.map(|f| f.node), &marks);
        let mut out = Plan { marks, why: account, ..Plan::default() };
        if let Some(f) = found {
            let ok = match self.restore(owner, f) {
                Ok(()) => true,
                Err(e) => {
                    crate::prompt_cache_note::note(format_args!(
                        "restoring {} tokens failed ({e}); prefilling from the start",
                        f.at
                    ));
                    false
                }
            };
            if ok {
                let h = self.hand(f, adopt)?;
                out.from = h.from;
                out.parts = h.parts;
                out.copies = h.copies;
            }
            self.resumed(f, prompt, ok);
        }
        out.why = out.why.ended(out.from);
        Ok(out)
    }

    /// `begin` for a store with no checkpoint: the deepest matched page edge,
    /// its path adopted, nothing restored.
    ///
    /// Upstream: `prompt_radix.zig:312  fn beginPages`.
    fn begin_pages(
        &mut self,
        q: &Query<'_>,
        history_len: u32,
        shared: &[u32],
        _owner: *mut core::ffi::c_void,
        adopt: &mut Vec<u32>,
    ) -> Result<Plan, RadixError> {
        let prompt = q.key;
        let limit_at = if prompt.len() < self.past() as usize + 1 {
            0
        } else {
            (prompt.len() as u32 - self.past()) / self.rules.page * self.rules.page
        };
        let hit = if limit_at == 0 {
            None
        } else {
            let ok = self.resumable(q);
            self.tree
                .as_ref()
                .unwrap()
                .deepest_page(q.key_of(prompt.len()), limit_at as usize, &ok)
        };
        let mut from: u32 = hit.map_or(0, |h| h.at);
        // a tail past the deepest edge: it is an entry, so it resumes as one
        let tail: Option<State> = if self.tails { self.find_prompt(q) } else { None }; // a page-only store's entries are tails
        let deeper = tail.is_some_and(|f| f.at > from);
        if let Some(f) = tail
            && deeper
        {
            from = f.at;
        }
        let account = self.diagnose(q, from);
        let planned = match tail {
            Some(f) if deeper => {
                let last: Vec<u32> = self.tree.as_ref().unwrap().entry_last(f).to_vec();
                self.marks(q, from, history_len, shared, &last)
            }
            _ => self.marks(q, from, history_len, shared, &[]),
        };
        let marks = self.fitting(q, &planned);
        let pin: Option<u32> = if deeper { tail.map(|f| f.node) } else { hit.map(|h| h.node) };
        if let Some(n) = pin {
            // the room made for the marks never prunes the path this pass resumes
            self.tree.as_mut().unwrap().pin(n);
        }
        self.reserve(q, pin, &marks);
        if let Some(n) = pin {
            self.tree.as_mut().unwrap().unpin(n);
        }
        let mut out = Plan { marks, why: account, ..Plan::default() };
        if deeper {
            let f = tail.unwrap();
            let h = self.hand(f, adopt)?;
            out.from = h.from;
            out.parts = h.parts;
            out.copies = h.copies;
            self.resumed(f, prompt, true);
            return Ok(out);
        }
        let Some(h) = hit else {
            if let Some(t) = self.tree.as_mut() {
                t.note_miss();
            }
            return Ok(out);
        };
        {
            let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
            self.tree.as_mut().unwrap().take_to(h, adopt, at.get());
        }
        if let Some(t) = self.tree.as_mut() {
            t.note_hit();
        }
        out.from = from;
        Ok(out)
    }

    /// The deepest state (an end or a tail) `q` resumes exactly: its words and
    /// lookahead a prefix, a token left.
    ///
    /// Upstream: `prompt_radix.zig:245  pub fn find` (the index-side `find`
    /// above is `sessions/store.zig:163`, another store).
    pub fn find_prompt(&self, q: &Query<'_>) -> Option<prompt_radix::State> {
        let prompt = q.key;
        if !self.on() || prompt.len() < self.past() as usize + 1 {
            return None;
        }
        let t = self.tree.as_ref()?;
        let k = q.key_of(prompt.len());
        let limit_at = prompt.len() as u32 - self.past();
        let ok = self.resumable(q);
        let end = t
            .deepest(k, (limit_at / self.rules.page * self.rules.page) as usize, &ok)
            .map(|n| prompt_radix::State { node: n, tail: None, at: t.node_end(n) });
        if !self.tails {
            return end;
        }
        let tail = t.deepest_tail(k, limit_at as usize, &ok)?;
        Some(match end {
            Some(e) if e.at >= tail.at => e,
            _ => tail,
        })
    }

    /// A kept state a peer could not resume goes, so later prompts do not ask
    /// for it again.
    ///
    /// Upstream: `prompt_radix.zig:401  pub fn forget`.
    pub fn forget_prompt(&mut self, q: &Query<'_>, at: u32) {
        let n = q.key.len().min(at as usize + self.past() as usize);
        let cut = Query { key: &q.key[..n], prompt_len: n as u32, ..*q };
        let Some(f) = self.find_prompt(&cut) else { return };
        if f.at != at {
            return;
        }
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        if let Some(t) = self.tree.as_mut() {
            // a failed state: counted, then evicted as expired
            t.resume(f, cut.key, false, at.get());
        }
    }

    /// Evicts until `want` pool pages are free and not promised; false when
    /// the tree cannot give that many.
    ///
    /// Upstream: `prompt_radix.zig:568  pub fn reclaim`.
    pub fn reclaim(&mut self, want: usize) -> bool {
        if self.available_pages() < want
            && let Some(d) = self.page_disk.clone()
        {
            d.pressure(self);
        }
        let parts = self.tree.as_ref().is_some_and(|t| t.prefix_group() > 0) || self.tails;
        if parts {
            loop {
                if self.available_pages() >= want {
                    break;
                }
                let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
                let Some(t) = self.tree.as_mut() else { break };
                if !t.evict_part_victim(at.get()) {
                    break;
                }
            }
        }
        loop {
            if self.available_pages() >= want {
                return true;
            }
            if !self.evict_leaf() {
                return false;
            }
        }
    }

    /// Free pages the tree's page owner has.
    fn available_pages(&mut self) -> usize {
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        at.get().available()
    }

    /// One log line after a prompt pass: where it resumed, how many states it
    /// kept, and what the tree holds.
    ///
    /// Upstream: `prompt_radix_bookkeeping.zig:16  pub fn report` (the disk's
    /// counts line waits on the disk's `Counts`).
    pub fn report(&self, prompt: usize, from: u32, kept: u64) {
        if cfg!(test) {
            return;
        }
        let (snaps, pages, bytes, c) = match self.tree.as_ref() {
            Some(t) => (t.snaps(), t.held_pages(), self.held_bytes(), t.counts()),
            None => (0, 0, 0, prompt_radix::RadixCounts::default()),
        };
        eprintln!(
            "prompt cache: {prompt} tokens, resumed at {from}, kept {kept}; {snaps} states and {pages} pages ({} MiB) of {} states and {} pages (hits {}, misses {}, evicted {}, refused {}, failed {})",
            bytes >> 20,
            self.limits.snaps,
            self.limits.pages,
            c.hits,
            c.misses,
            c.evicted,
            c.refused,
            c.failed
        );
        if let Some(d) = self.page_disk.as_ref()
            && let Some(line) = d.report_line()
        {
            eprintln!("{line}");
        }
    }

    /// Makes one saved-state slot available before a checked disk state is
    /// imported.
    ///
    /// Upstream: `prompt_radix.zig:237  pub fn diskRoom`.
    pub fn disk_room(&mut self, q: &Query<'_>) -> bool {
        while !self.page_only && self.snaps() >= self.limits.snaps {
            if !self.evict_one(q.key_of(q.prompt_len as usize), None) {
                return false;
            }
        }
        true
    }

    /// A resume's copies are done (the stream mapped its own pages from
    /// them): each source's hold goes back.
    ///
    /// Upstream: `prompt_radix.zig:357  pub fn finish`.
    pub fn finish(&mut self, owner: *mut core::ffi::c_void, copies: &[prompt_radix::Copy]) {
        if copies.is_empty() {
            return;
        }
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        if let Some(t) = self.tree.as_mut() {
            t.finish_copies(owner, copies, at.get());
        }
    }

    /// The snapshots the tree holds (0 without one).
    fn snaps(&self) -> usize {
        self.tree.as_ref().map_or(0, |t| t.snaps())
    }

    /// Bytes the tree holds: its pages and its snapshots.
    ///
    /// Upstream: `prompt_radix_tree.zig:506  pub fn held`.
    fn held_bytes(&self) -> u64 {
        let Some(t) = self.tree.as_ref() else { return 0 };
        if let Some(pages) = self.radix_pages.as_deref() {
            return t.held_bytes(pages);
        }
        let world = self.pool.book.world;
        let page_bytes = self.pool.layout.page_bytes(world);
        let pages = prompt_radix::BookPagesRef { book: &self.pool.book, page_bytes };
        t.held_bytes(&pages)
    }

    /// Every kept state and page dropped (a flush, or weights that moved):
    /// what it held, as `report` counts it.
    ///
    /// Upstream: `prompt_radix_flush.zig:11  pub fn clear`.
    pub fn clear(&mut self) -> prompt_radix::Cleared {
        self.flush(0).expect("a zero flush is always supported")
    }

    /// Whether a flush retaining `count` states is allowed: a page-only store
    /// keeps no entries.
    ///
    /// Upstream: `prompt_radix_flush.zig:15  pub fn canFlush`.
    pub fn can_flush(&self, count: u32) -> bool {
        count == 0 || !self.page_only
    }

    /// A flush keeps the newest complete states and every prefix page they
    /// need; only between passes.
    ///
    /// Upstream: `prompt_radix_flush.zig:20  pub fn flush`.
    ///
    /// # Errors
    /// [`prompt_radix::UnsupportedRetain`] when a page-only store is asked to
    /// retain states.
    pub fn flush(
        &mut self,
        count: u32,
    ) -> Result<prompt_radix::Cleared, prompt_radix::UnsupportedRetain> {
        if !self.can_flush(count) {
            return Err(prompt_radix::UnsupportedRetain);
        }
        let before = prompt_radix::Cleared { states: self.snaps(), bytes: self.held_bytes() };
        self.retain_states(count);
        self.shared_keys.clear();
        let after = prompt_radix::Cleared { states: self.snaps(), bytes: self.held_bytes() };
        Ok(prompt_radix::Cleared {
            states: before.states - after.states,
            bytes: before.bytes - after.bytes,
        })
    }

    /// The newest `count` states kept, the rest evicted oldest first; empty
    /// nodes pruned.
    ///
    /// Upstream: `prompt_radix_flush.zig:28  pub fn retain`.
    fn retain_states(&mut self, count: u32) {
        if count == 0 || self.snaps() == 0 {
            let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
            if let Some(t) = self.tree.as_mut() {
                t.clear(at.get());
            }
            return;
        }
        while self.snaps() > count as usize {
            let Some(oldest) = self.tree.as_ref().and_then(|t| t.oldest_state()) else { break };
            let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
            if let Some(t) = self.tree.as_mut() {
                t.evict_at_state(oldest, at.get());
            }
        }
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        if let Some(t) = self.tree.as_mut() {
            t.prune_empty(at.get());
        }
    }

    /// Whether a keep at `at` adds a tail: off a page edge, where the store
    /// keeps entries.
    ///
    /// Upstream: `prompt_radix.zig:170  fn addsTail`.
    fn adds_tail(&self, at: u32) -> bool {
        at % self.rules.page != 0 && (!self.page_only || self.limits.snaps > 0)
    }

    /// The rules a cut obeys: a page edge, or with tails any row, on the
    /// request's chunk schedule.
    ///
    /// Upstream: `prompt_radix.zig:163  fn cuts`.
    fn cuts(&self) -> crate::prompt_rules::Rules {
        let mut r = self.rules;
        if self.tails {
            r.page = 1;
        }
        r
    }

    /// Ids a tail at `at` adds: one held copy a prefix group.
    ///
    /// Upstream: `prompt_radix.zig:175  fn tailIds`.
    fn tail_ids(&self, at: u32) -> usize {
        if self.adds_tail(at) { self.per() } else { 0 }
    }

    /// Page ids a logical page: one per prefix group.
    ///
    /// Upstream: `prompt_radix.zig:185  fn per`.
    fn per(&self) -> usize {
        self.tree.as_ref().map_or(1, |t| t.per())
    }

    /// The least valuable state to free, never at `skip`; false when none.
    ///
    /// Upstream: `prompt_radix.zig:232  evict_mod.victim` and `evictAt`.
    fn evict_victim(&mut self, key: Key<'_>, skip: Option<u32>) -> bool {
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        match self.tree.as_mut() {
            Some(t) => t.evict_victim(key, skip, at.get()),
            None => false,
        }
    }

    /// The least valuable thing to free: an entry, or for a store without
    /// entries an idle leaf; false when none.
    ///
    /// Upstream: `prompt_radix.zig:230  fn evictOne`.
    fn evict_one(&mut self, key: Key<'_>, skip: Option<u32>) -> bool {
        if self.page_only && self.evict_leaf() {
            return true;
        }
        self.evict_victim(key, skip)
    }

    /// One idle leaf evicted; false when none.
    ///
    /// Upstream: `prompt_radix.zig:221  fn limit` (its leaf loop).
    fn evict_leaf(&mut self) -> bool {
        let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
        match self.tree.as_mut() {
            Some(t) => t.evict_leaf(at.get()),
            None => false,
        }
    }

    /// The tree may hold `limits` from now on: what passes them goes first.
    ///
    /// Upstream: `prompt_radix.zig:218  pub fn limit`.
    pub fn limit(&mut self, limits: Limits) {
        self.limits = limits;
        while self.tree.as_ref().is_some_and(|t| t.snaps() > limits.snaps) {
            if !self.evict_victim(Key::default(), None) {
                break;
            }
        }
        while self.tree.as_ref().is_some_and(|t| t.held_pages() > limits.pages) {
            if !self.evict_leaf() {
                break;
            }
        }
    }

    /// At `at` the tree takes the ids of `mine` (page-major, `per` a page) it
    /// lacks, and the snapshot; `path` its ids.
    ///
    /// Upstream: `prompt_radix.zig:469  pub fn keep`.
    pub fn keep(
        &mut self,
        q: &Query<'_>,
        at: u32,
        owner: *mut core::ffi::c_void,
        mine: &[u32],
        path: &mut [u32],
    ) -> Kept {
        self.keep_parts(q, at, owner, mine, &[], path)
    }

    /// `keep` with retained groups' pages through `at` (one entry a part); at
    /// a tail `mine` ends with its partial page.
    ///
    /// Upstream: `prompt_radix.zig:474  pub fn keepParts`.
    pub fn keep_parts(
        &mut self,
        q: &Query<'_>,
        at: u32,
        owner: *mut core::ffi::c_void,
        mine: &[u32],
        retained: &[Retained<'_>],
        path: &mut [u32],
    ) -> Kept {
        let kept = self.keep_parts_inner(q, at, owner, mine, retained, path);
        if !kept.held {
            self.refused(q, at);
        }
        kept
    }

    /// Where the pass's why account: the longest shared prefix and the reason
    /// it resumed no deeper.
    ///
    /// Upstream: `prompt_radix.zig:268  why.diagnose`.
    pub fn diagnose(&self, q: &Query<'_>, from: u32) -> crate::why::Why {
        match self.tree.as_ref() {
            Some(t) => t.diagnose(q, from, self.rules, self.tails, self.on()),
            None => crate::why::Why::default(),
        }
    }

    /// A refused cut recorded in the tree's removal history.
    ///
    /// Upstream: `paged_why.zig:92  pub fn refused`.
    fn refused(&mut self, q: &Query<'_>, at: u32) {
        let n = at as usize + self.rules.lookahead as usize;
        if at > 0 && n <= q.key.len() {
            let k = q.key_of(n);
            if let Some(t) = self.tree.as_mut() {
                t.record_refused(k, n, at);
            }
        }
    }

    /// `keep`'s body: the checks, the match, room, then the state.
    ///
    /// Upstream: `prompt_radix.zig:479  fn keepPartsInner`.
    fn keep_parts_inner(
        &mut self,
        q: &Query<'_>,
        at: u32,
        owner: *mut core::ffi::c_void,
        mine: &[u32],
        retained: &[Retained<'_>],
        path: &mut [u32],
    ) -> Kept {
        let prompt = q.key;
        let page = self.rules.page as usize;
        let np = at as usize / page; // whole logical pages below `at`
        let r = at % self.rules.page; // rows past them: a tail's
        let Some(per) = self.tree.as_ref().map(|t| t.per()) else {
            return Kept::default();
        };
        let whole = np * per;
        if !self.on()
            || !prompt_radix::keyed(q)
            || !prompt_radix::usable(self.cuts(), q, at)
            || at + self.rules.lookahead > prompt.len() as u32
            || mine.len() != whole + usize::from(r > 0) * per
            || path.len() != whole
        {
            return Kept::default();
        }
        // only prefilled rows: decoded ones need decode spans
        if at + self.rules.lookahead > q.prefilled.unwrap_or(q.prompt_len) {
            crate::prompt_cache_note::note(format_args!(
                "kept nothing at {at} tokens: past the {} rows this pass prefills",
                q.prefilled.unwrap_or(q.prompt_len)
            ));
            return Kept::default();
        }
        if !self.tree.as_ref().unwrap().fits(at, retained) {
            return Kept::default();
        }
        let clock = self.tree.as_mut().unwrap().tick();
        let tailed = self.adds_tail(at);
        let entry_kept = !self.page_only || tailed; // a page-only store keeps only a tail's entry
        // a page past which the lookahead differs is another page
        let tokens = &prompt[..np * page + self.rules.lookahead as usize];
        let full = q.key_of(at as usize + self.rules.lookahead as usize);
        let flagged = self.shared_keys.contains(&prompt_radix::shared_key(&full));
        loop {
            let mut last: Option<u32> = None;
            let got = self
                .tree
                .as_ref()
                .unwrap()
                .held_prefix(q.key_of(tokens.len()), np, Some(path), &mut last);
            // a page-only store: the path is the tree's already
            if !entry_kept && got == np {
                return Kept { held: r == 0, shared: whole };
            }
            let edge = if got < np {
                None
            } else if np == 0 {
                Some(self.tree.as_ref().unwrap().root())
            } else {
                match last {
                    Some(l) if self.tree.as_ref().unwrap().node_end(l) == at - r => Some(l),
                    _ => None,
                }
            };
            if let Some(n) = edge
                && self.tree.as_mut().unwrap().take_state(n, r, full, flagged)
            {
                return Kept { held: true, shared: whole };
            }
            // every id the keep adds to the holds
            let tail_ids = self.tail_ids(at);
            let ids = {
                let mut book = pages_at(&mut self.radix_pages, &mut self.pool);
                let t = self.tree.as_ref().unwrap();
                (np - got) * per + t.ids(at, retained, book.get()) + tail_ids
            };
            let room = {
                let t = self.tree.as_ref().unwrap();
                t.held_pages() + ids <= self.limits.pages
                    && (!entry_kept || t.snaps() < self.limits.snaps)
            };
            if room {
                break;
            }
            if !self.evict_one(q.key_of(prompt.len()), None) {
                self.tree.as_mut().unwrap().note_refused();
                crate::prompt_cache_note::note(format_args!("kept nothing at {at} tokens: no room"));
                return Kept { held: false, shared: got * per };
            }
        }
        let node = {
            let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
            self.tree
                .as_mut()
                .unwrap()
                .insert(q.key_of(tokens.len()), &mine[..whole], path, at.get())
        };
        if !entry_kept {
            if let Some(d) = self.page_disk.clone() {
                d.kept(self, q, node);
            }
            self.tree.as_mut().unwrap().note_kept();
            return Kept { held: r == 0, shared: whole };
        }
        let state = KeepState {
            node,
            owner,
            at,
            retained,
            full,
            r,
            partial: &mine[whole..],
            born: prompt.len() as u32,
            used: clock,
            last: prompt,
            shared: flagged,
            tailed,
        };
        let out = {
            let mut at = pages_at(&mut self.radix_pages, &mut self.pool);
            self.tree.as_mut().unwrap().keep_state(state, at.get())
        };
        match out {
            Ok(()) => {
                if !tailed
                    && let Some(d) = self.page_disk.clone()
                {
                    d.kept(self, q, node);
                }
                Kept { held: true, shared: whole }
            }
            Err(e) => self.fail(at, e, whole),
        }
    }

    /// A failed keep: counted and logged; the stream keeps what it had.
    ///
    /// Upstream: `prompt_radix.zig:561  fn fail`.
    fn fail(&mut self, at: u32, err: prompt_radix::RadixError, shared: usize) -> Kept {
        if let Some(t) = self.tree.as_mut() {
            t.note_failed();
        }
        crate::prompt_cache_note::note(format_args!(
            "keeping {at} tokens failed ({err}); a later turn prefills them"
        ));
        Kept { held: false, shared }
    }

    /// The entry `id`.
    ///
    /// Upstream: `store.zig:158  pub fn entry`.
    pub fn entry(&self, id: u32) -> &prefix::Entry<Extra> {
        self.index.entry(id)
    }

    /// An entry's removal on record, keyed so a later prompt can recompute it;
    /// the same entry renames.
    ///
    /// Upstream: `store_miss.zig:32  pub fn note`.
    pub fn note(&mut self, pos: u64, key: Digest, reason: Reason) {
        for g in &mut self.removed {
            if g.pos == pos && g.key == key {
                g.reason = reason;
                return;
            }
        }
        self.removed[self.removed_next as usize] = Gone { pos, key, reason };
        self.removed_next = ((self.removed_next as usize + 1) % self.removed.len()) as u8;
    }

    /// The deepest recorded removal that still prefixes `prompt` past
    /// `shared` (its key recomputed over it).
    ///
    /// Upstream: `store_miss.zig:44  fn goneMatch`.
    fn gone_match(&self, tag: u32, prompt: &[i32], d: &[Digest], shared: u32) -> Option<Gone> {
        let page = self.pool.book.page as usize;
        let mut best: Option<Gone> = None;
        for g in self.removed {
            if g.pos == 0
                || g.pos > prompt.len() as u64
                || g.pos <= u64::from(shared)
                || best.is_some_and(|b| g.pos <= b.pos)
            {
                continue;
            }
            let full = (g.pos / page as u64) as usize;
            let node = if full == 0 { prefix::root(tag) } else { d[full - 1] };
            let key = prefix::entry_key(&node, g.pos, &prompt[full * page..g.pos as usize]);
            if key == g.key {
                best = Some(g);
            }
        }
        best
    }

    /// `find`'s account of the lookup: a removal past `shared` names it, else
    /// the path's shape does.
    ///
    /// Upstream: `store_miss.zig:54  pub fn missOf`.
    pub fn miss_of(&self, tag: u32, prompt: &[i32], d: &[Digest], l: Look) -> Miss {
        let resumed: u32 = match l.best {
            Some(id) => self.index.entry(id).pos as u32,
            None => 0,
        };
        let mut shared = l.shared.max(resumed);
        if l.inside {
            shared = prompt.len() as u32;
        }
        let g = self.gone_match(tag, prompt, d, shared);
        if let Some(r) = g {
            shared = shared.max(r.pos as u32);
        }
        let reason = if let Some(r) = g {
            r.reason
        } else if l.inside {
            Reason::EndsInside
        } else if l.best.is_none() {
            if l.shared == 0 { Reason::Cold } else { Reason::PromptChanged }
        } else if shared > resumed {
            Reason::BetweenMarks
        } else {
            Reason::None
        };
        Miss { reason, shared, resumed }
    }
}

/// The store's pool as the tree's page contract (a page's bytes from the
/// layout).
fn book_pages<'a>(pool: &'a mut crate::session_pool::Pool<'_>) -> prompt_radix::BookPages<'a> {
    let world = pool.book.world;
    let page_bytes = pool.layout.page_bytes(world);
    prompt_radix::BookPages { book: &mut pool.book, page_bytes }
}

/// The pages a radix-side call drives: the family's KV pool when installed,
/// else the store's own pool book.
pub enum PagesAt<'a> {
    Book(prompt_radix::BookPages<'a>),
    External(&'a mut (dyn prompt_radix::Pages + 'a)),
}

impl PagesAt<'_> {
    pub fn get(&mut self) -> &mut dyn prompt_radix::Pages {
        match self {
            PagesAt::Book(b) => b,
            PagesAt::External(e) => *e,
        }
    }
}

pub fn pages_at<'a>(
    external: &'a mut Option<Box<dyn prompt_radix::Pages>>,
    pool: &'a mut crate::session_pool::Pool<'_>,
) -> PagesAt<'a> {
    match external {
        Some(p) => PagesAt::External(p.as_mut()),
        None => PagesAt::Book(book_pages(pool)),
    }
}

/// What the RAM tier and the park policy keep.
///
/// Upstream: `store.zig:34  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Bounded state the RAM tier keeps (least recently used entries go past
    /// it).
    pub ram_bytes: u64,
    /// Idle chats and entry-only pool bytes: None is unlimited; zero retains no
    /// idle residency.
    pub chats: Option<u32>,
    pub resident_bytes: Option<u64>,
    /// Park an evicted chat's older turns too (default: drop them, the leaf's
    /// file covers them).
    pub park_prefixes: bool,
    /// Drop, never write, an entry a newer entry of its chain covers.
    pub skip_covered: bool,
    /// Write a newer turn as a delta on the file its leading pages came from.
    pub delta: bool,
    /// Parks and restores on the tier thread (settled by the plan).
    pub async_io: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            ram_bytes: 512 << 20,
            chats: None,
            resident_bytes: None,
            park_prefixes: false,
            skip_covered: true,
            delta: true,
            async_io: false,
        }
    }
}

/// One lookup's hit: the entry's id, whether its pages are in RAM, and its
/// position.
///
/// Upstream: `store.zig:69  pub const Hit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hit {
    pub id: u32,
    pub ram: bool,
    pub pos: u64,
}

/// The store's counters.
///
/// Upstream: `store.zig:80  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub saves: u64,
    pub dups: u64,
    pub hits_ram: u64,
    pub hits_disk: u64,
    pub parks: u64,
    pub delta_parks: u64,
    pub drops: u64,
    pub covered_drops: u64,
    pub chat_evictions: u64,
    pub park_ns: u64,
    pub restore_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream has none): the policy defaults the
    /// admission relies on and the zeroed counters.
    #[test]
    fn the_policy_defaults_and_counters_pin() {
        let p = Policy::default();
        assert_eq!(p.ram_bytes, 512 << 20);
        assert_eq!(p.chats, None);
        assert_eq!(p.resident_bytes, None);
        assert!(!p.park_prefixes);
        assert!(p.skip_covered && p.delta && !p.async_io);
        assert_eq!(Stats::default(), Stats { saves: 0, dups: 0, hits_ram: 0, hits_disk: 0, parks: 0, delta_parks: 0, drops: 0, covered_drops: 0, chat_evictions: 0, park_ns: 0, restore_ns: 0 });
        assert_eq!(Hit::default(), Hit { id: 0, ram: false, pos: 0 });
    }
    /// The port adds this walk: a bounded state's bytes, owned blobs and
    /// release through the trait, and an entry's chain ends start at none.
    #[test]
    fn a_bounded_state_and_an_entries_defaults() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct Fake {
            released: Rc<Cell<u32>>,
        }
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 {
                12
            }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
                Ok(vec![OwnedBlob { name: "taps".into(), bytes: vec![1, 2] }])
            }
            fn release(&mut self) {
                self.released.set(self.released.get() + 1);
            }
            fn logical_bytes(&self) -> Option<u64> {
                Some(8)
            }
        }
        let released = Rc::new(Cell::new(0));
        let mut b: Box<dyn Bounded> = Box::new(Fake { released: Rc::clone(&released) });
        assert_eq!(b.nbytes(), 12);
        assert_eq!(b.logical_bytes(), Some(8));
        assert_eq!(b.blobs().unwrap(), [OwnedBlob { name: "taps".into(), bytes: vec![1, 2] }]);
        b.release();
        assert_eq!(released.get(), 1);
        let e = Extra::default();
        assert_eq!((e.job, e.older, e.newer), (None, NONE, NONE));
        assert!(!e.file && e.bounded.is_none() && e.pages.is_empty());
    }

    /// The port adds this walk: the miss reasons' default is none, and a gone
    /// record remembers its position, key and reason.
    #[test]
    fn miss_reasons_and_a_gone_record() {
        assert_eq!(Reason::default(), Reason::None);
        assert_eq!(Miss::default(), Miss { reason: Reason::None, shared: 0, resumed: 0 });
        let g = Gone { pos: 512, key: [7; 16], reason: Reason::Expired };
        assert_eq!(g.pos, 512);
        assert_eq!(g.reason, Reason::Expired);
        assert_ne!(Reason::Cold, Reason::Evicted);
    }

    /// The port adds this walk: a removal past the shared depth is named by
    /// its reason, a prompt that parts from a stored path reads prompt
    /// changed, and an inside entry ends the resume.
    #[test]
    fn a_removal_names_the_miss_and_the_path_shape_fills_the_rest() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let prompt: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let d = s.digests(1, &prompt).to_vec();
        let look = |best, shared, inside| Look { best, shared, inside };
        // nothing recorded: a cold prompt
        assert_eq!(s.miss_of(1, &prompt, &d, look(None, 0, false)), Miss { reason: Reason::Cold, shared: 0, resumed: 0 });
        // a stored path shares four tokens, then parts
        assert_eq!(s.miss_of(1, &prompt, &d, look(None, 4, false)).reason, Reason::PromptChanged);
        // the whole prompt is kept
        assert_eq!(s.miss_of(1, &prompt, &d, look(None, 0, true)).reason, Reason::EndsInside);
        // a hit at 2 with a mark between
        s.index.entries.push(prefix::Entry { key: [0; 16], tag: 0, pos: 2, node: 0, tail: Vec::new(), ram: false, next_at: u32::MAX, prev_at: u32::MAX, live: true, extra: Extra::default() });
        let hit = s.miss_of(1, &prompt, &d, look(Some(0), 4, false));
        assert_eq!((hit.reason, hit.resumed), (Reason::BetweenMarks, 2));
        // the same hit, a removal past it: the removal's reason wins
        let key = prefix::entry_key(&d[0], 6, &prompt[4..6]);
        s.note(6, key, Reason::Expired);
        let m = s.miss_of(1, &prompt, &d, look(Some(0), 4, false));
        assert_eq!((m.reason, m.shared), (Reason::Expired, 6));
        // the same entry renames, it does not take a second slot
        s.note(6, key, Reason::Evicted);
        let m = s.miss_of(1, &prompt, &d, look(Some(0), 4, false));
        assert_eq!(m.reason, Reason::Evicted);
        assert_eq!(s.removed.iter().filter(|g| g.pos == 6).count(), 1);
        // a second record at the same position with another key does not
        // displace the matching one
        s.note(6, [9; 16], Reason::Evicted);
        let m = s.miss_of(1, &prompt, &d, look(Some(0), 4, false));
        assert_eq!(m.reason, Reason::Evicted);
        // a record whose key no prompt can match is not named at all:
        // the ring wraps and the stale ones fall out
        let mut t = Store::new(Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap(), Policy::default());
        t.note(6, [9; 16], Reason::Evicted);
        let td = t.digests(1, &prompt).to_vec();
        assert_eq!(t.miss_of(1, &prompt, &td, look(None, 0, false)).reason, Reason::Cold);
    }

    /// The port adds this walk: the RAM LRU links newest-first, unlinks both
    /// ends, and a touch moves only a RAM entry.
    #[test]
    fn the_ram_lru_links_unlinks_and_touches() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        for _ in 0..3 {
            s.index.entries.push(prefix::Entry { key: [0; 16], tag: 0, pos: 0, node: 0, tail: Vec::new(), ram: true, next_at: u32::MAX, prev_at: u32::MAX, live: true, extra: Extra::default() });
        }
        s.link(0);
        s.link(1);
        s.link(2);
        assert_eq!((s.oldest, s.newest), (0, 2));
        s.touch(0);
        assert_eq!((s.oldest, s.newest), (1, 0));
        assert_eq!(s.clock, 1);
        assert_eq!(s.index.entries[0].extra.used, 1);
        // a non-RAM entry keeps its place
        s.index.entries[1].ram = false;
        s.touch(1);
        assert_eq!((s.oldest, s.newest), (1, 0));
        // unlinking leaves the middle entry at both ends, then empties them
        s.unlink(2);
        s.unlink(0);
        assert_eq!((s.oldest, s.newest), (1, 1));
        s.unlink(1);
        assert_eq!((s.oldest, s.newest), (NONE, NONE));
    }

    /// The port adds this walk: a non-RAM entry's ids come from the prompt,
    /// checked against its key; without one the read refuses.
    #[test]
    fn a_non_ram_entrys_history_is_the_checked_prompt_prefix() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let prompt: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let d = s.digests(1, &prompt).to_vec();
        let key = prefix::entry_key(&d[0], 4, &[]);
        s.index.entries.push(prefix::Entry { key, tag: 1, pos: 4, node: 0, tail: Vec::new(), ram: false, next_at: u32::MAX, prev_at: u32::MAX, live: true, extra: Extra::default() });
        let mut out = [0i32; 4];
        s.history_of(0, Some(&prompt), &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4]);
        assert_eq!(s.history_of(0, None, &mut out), Err(HistoryError::NotInRam));
        let mut short = [0i32; 3];
        assert_eq!(s.history_of(0, Some(&prompt), &mut short), Err(HistoryError::BadLength));
        s.index.entries[0].key = [9; 16];
        assert_eq!(s.history_of(0, Some(&prompt), &mut out), Err(HistoryError::NotTheEntry));
    }

    /// The port adds this walk: leaving RAM releases the pages and bounded
    /// state; an entry no file holds goes with a miss note, one a file holds
    /// stays indexed.
    #[test]
    fn leaving_ram_releases_and_removes_only_unfiled_entries() {
        use crate::session_pool::{Layout, Pool};
        use std::cell::Cell;
        use std::rc::Rc;
        struct Fake {
            released: Rc<Cell<u32>>,
        }
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 {
                12
            }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
                Ok(Vec::new())
            }
            fn release(&mut self) {
                self.released.set(self.released.get() + 1);
            }
        }
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let prompt: [i32; 4] = [1, 2, 3, 4];
        let d = s.digests(0, &prompt).to_vec();
        let id = s.index.insert(0, &prompt, &d, true, Extra::default()).id;
        let released = Rc::new(Cell::new(0));
        let pg = s.pool.book.take_at(0).unwrap();
        {
            let e = &mut s.index.entries[id as usize];
            e.extra.pages = vec![pg];
            e.extra.bounded = Some(std::rc::Rc::new(std::cell::RefCell::new(Box::new(Fake { released: Rc::clone(&released) }) as Box<dyn Bounded>)));
        }
        s.ram_count = 1;
        s.bounded_total = 12;
        s.link(id);
        s.leave_ram(id).unwrap();
        assert_eq!(released.get(), 1);
        assert_eq!((s.ram_count, s.bounded_total), (0, 0));
        assert_eq!((s.oldest, s.newest), (NONE, NONE));
        assert!(!s.index.entries[id as usize].live);
        assert_eq!(s.removed[0].reason, Reason::Evicted);
        // a filed entry stays, unflagged for RAM
        let id = s.index.insert(1, &prompt, &d, true, Extra { file: true, ..Extra::default() }).id;
        let pg = s.pool.book.take_at(1).unwrap();
        s.index.entries[id as usize].extra.pages = vec![pg];
        s.ram_count = 1;
        s.link(id);
        s.leave_ram(id).unwrap();
        assert_eq!(s.ram_count, 0);
        assert!(s.index.entries[id as usize].live);
        assert!(!s.index.entries[id as usize].ram);
        assert!(s.index.entries[id as usize].extra.pages.is_empty());
    }

    /// The port adds this walk: an NVMe entry the budget evicts leaves the
    /// store's index with an evicted note, and its file is unlinked.
    #[test]
    fn the_budgets_evictions_leave_the_index() {
        use crate::session_disk::{Disk, Options, WriteSrc};
        use crate::session_pool::{Layout, Pool};
        struct NoStore;
        impl crate::session_pagestore::PageStore for NoStore {
            fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> { Ok(0) }
            fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
        }
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-trim-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = Disk::open(Options { root: &root_text, world: 1, ..Options::default() }).unwrap();
        let mut s = Store::new(pool, Policy::default()).with_tier(disk);
        let prompt = [1i32, 2];
        let d = s.digests(0, &prompt).to_vec();
        let id = s.index.insert(0, &prompt, &d, false, Extra { file: true, ..Extra::default() }).id;
        let key = s.index.entry(id).key;
        let mut store = NoStore;
        let ids = [1i32, 2];
        let mut src = WriteSrc { key, base: None, tag: 0, kind: 0, page: 4, pos: 2, first_page: 0, npages: 1, ids: &ids, store: &mut store, fence: 0, families: &[], pages: &[], blobs: &[], measure: 0 };
        let size = s.disk.as_mut().unwrap().write_file(&mut src).unwrap();
        s.disk.as_mut().unwrap().register(&src, size).unwrap();
        s.disk.as_mut().unwrap().opts.budget = 0;
        s.trim_disk().unwrap();
        assert!(!s.index.entries[id as usize].live);
        assert!(s.removed.iter().any(|g| g.reason == Reason::Evicted));
        assert!(s.disk.as_mut().unwrap().by_key.is_empty());
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: a RAM entry's pages adopt into the slot, the
    /// partial page is copied and pushed, its origin is capped and its
    /// bounded state handed over.
    #[test]
    fn restoring_a_ram_entry_fills_a_slot() {
        use crate::session_pagestore::Error as StoreError;
        use crate::session_pool::{Layout, Pool};
        struct NoStore;
        impl PageStore for NoStore {
            fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), StoreError> { Ok(()) }
            fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), StoreError> { Ok(()) }
            fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), StoreError> { Ok(()) }
            fn fence(&mut self) -> Result<u64, StoreError> { Ok(0) }
            fn wait_fence(&mut self, _: u64) -> Result<(), StoreError> { Ok(()) }
            fn publish(&mut self) -> Result<(), StoreError> { Ok(()) }
        }
        struct Fake;
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 { 4 }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> { Ok(Vec::new()) }
            fn release(&mut self) {}
        }
        let fams = [crate::session_pool::Family { name: "comp", ratio: 1, row_bytes: 8, split: false }];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default()).with_pages(Box::new(NoStore));
        let slot = s.pool.new_slot(64).unwrap();
        let a = s.pool.book.take_at(0).unwrap();
        let b = s.pool.book.take_at(1).unwrap();
        let prompt = [1i32, 2, 3, 4, 5];
        let d = s.digests(0, &prompt).to_vec();
        let id = s.index.insert(0, &prompt, &d, true, Extra::default()).id;
        {
            let e = &mut s.index.entries[id as usize];
            e.pos = 5;
            e.extra.pages = vec![a, b];
            e.extra.origin = Some(crate::session_pool::Origin { key: [7; 16], pages: 4 });
            e.extra.bounded = Some(std::rc::Rc::new(std::cell::RefCell::new(Box::new(Fake) as Box<dyn Bounded>)));
        }
        s.ram_count = 1;
        s.link(id);
        let bounded = s.restore_ram(id, slot).unwrap();
        assert_eq!(bounded.nbytes(), 4);
        assert_eq!(s.stats.hits_ram, 1);
        let sl = &s.pool.slots[slot as usize];
        assert_eq!(sl.len, 2);
        assert_eq!(sl.mapped()[0], a);
        assert_eq!(sl.origin, Some(crate::session_pool::Origin { key: [7; 16], pages: 1 }));
        assert!(s.index.entries[id as usize].extra.bounded.is_some());
        // a non-RAM entry refuses
        s.index.entries[id as usize].ram = false;
        assert!(matches!(s.restore_ram(id, slot), Err(RestoreError::NotInRam)));
    }

    /// The port adds this walk: a slot's pages publish as a RAM entry, and a
    /// second save of the same prompt releases its bounded state as a dup.
    #[test]
    fn a_slot_publishes_a_ram_entry_and_a_duplicate_releases() {
        use crate::session_pool::{Layout, Pool};
        use std::cell::Cell;
        use std::rc::Rc;
        struct Fake {
            released: Rc<Cell<u32>>,
        }
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 { 4 }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> { Ok(Vec::new()) }
            fn release(&mut self) { self.released.set(self.released.get() + 1); }
        }
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let slot = s.pool.new_slot(64).unwrap();
        s.pool.ensure(slot, 8).unwrap(); // two pages for two ids
        let ids = [1i32, 2];
        let released = Rc::new(Cell::new(0));
        let id = s.save(slot, Box::new(Fake { released: Rc::clone(&released) }), &ids, 0, 1).unwrap().unwrap();
        assert_eq!((s.ram_count, s.bounded_total, s.stats.saves), (1, 4, 1));
        assert_eq!((s.oldest, s.newest), (id, id));
        {
            let e = s.index.entry(id);
            assert!(e.ram);
            assert_eq!(e.extra.pages, s.pool.slots[slot as usize].mapped()[..1]);
            assert_eq!(e.extra.kind, 1);
        }
        // the same prompt again: the bounded state is released, not published
        let again = s.save(slot, Box::new(Fake { released: Rc::clone(&released) }), &ids, 0, 1).unwrap();
        assert_eq!(again, None);
        assert_eq!(released.get(), 1);
        assert_eq!(s.stats.dups, 1);
        assert_eq!(s.ram_count, 1);
    }

    /// The port adds this walk: a leaf whose first page no slot maps is an
    /// idle chat; a slot reference makes it live.
    #[test]
    fn an_idle_chat_is_a_leaf_no_slot_maps() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let prompt = [1i32, 2, 3, 4];
        let d = s.digests(0, &prompt).to_vec();
        let id = s.index.insert(0, &prompt, &d, true, Extra::default()).id;
        let pg = s.pool.book.take_at(0).unwrap();
        s.index.entries[id as usize].extra.pages = vec![pg];
        s.link(id);
        assert_eq!(s.resident().0, 1);
        s.pool.book.slot_refs[pg as usize] = 1;
        assert_eq!(s.resident().0, 0);
    }

    /// The port adds this walk: a kept entry or one with a job is never
    /// planned, and a page frees only when its last other holder goes.
    #[test]
    fn the_spill_plan_counts_a_page_only_at_its_last_holder() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let mut pool = Pool::init(Layout { families: &fams, page: 4 }, 64, 1, 0).unwrap(); // 16 pages
        for k in 0..14 {
            pool.book.take_at(k).unwrap();
        }
        let mut s = Store::new(pool, Policy::default());
        let prompt = [1i32, 2, 3, 4];
        let d = s.digests(0, &prompt).to_vec();
        let id = s.index.insert(0, &prompt, &d, true, Extra::default()).id;
        let pg = s.pool.book.take_at(14).unwrap();
        s.index.entries[id as usize].extra.pages = vec![pg];
        s.link(id);
        s.pool.book.refs[pg as usize] = 2;
        assert_eq!(s.pool.book.available(), 1);
        let mut out = Vec::new();
        // two pages short, the entry's page still held by another
        assert!(!s.plan_spill(2, &[], &mut out));
        assert_eq!(out, [id]);
        // kept: never planned
        out.clear();
        assert!(!s.plan_spill(2, &[id], &mut out));
        assert!(out.is_empty());
        // the last other holder gone: the page counts
        s.pool.book.refs[pg as usize] = 1;
        assert!(s.plan_spill(2, &[], &mut out));
        assert_eq!(out, [id]);
        // a job in flight protects it too
        s.index.entries[id as usize].extra.job = Some(1);
        out.clear();
        assert!(!s.plan_spill(2, &[], &mut out));
        assert!(out.is_empty());
        // nothing needed: no plan
        out.clear();
        assert!(s.plan_spill(1, &[], &mut out));
        assert!(out.is_empty());
    }

    /// The port adds this walk: an entry parks to the tier (its file indexed)
    /// and leaves RAM, and the RAM trim parks the LRU entries past the budget.
    #[test]
    fn an_entry_parks_to_the_tier_and_the_ram_trim_parks_the_rest() {
        use crate::session_disk::{Disk, Options};
        use crate::session_pool::{Layout, Pool};
        struct NoStore;
        impl PageStore for NoStore {
            fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> { Ok(0) }
            fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
        }
        struct Fake;
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 { 8 }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> { Ok(Vec::new()) }
            fn release(&mut self) {}
        }
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-park-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = Disk::open(Options { root: &root_text, world: 1, min_tokens: 0, ..Options::default() }).unwrap();
        let mut s = Store::new(pool, Policy::default())
            .with_tier(disk)
            .with_pages(Box::new(NoStore));
        let slot = s.pool.new_slot(16).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let ids = [1i32, 2, 3, 4];
        let id = s.save(slot, Box::new(Fake), &ids, 0, 0).unwrap().unwrap();
        let key = s.index.entry(id).key;
        assert_eq!(s.ram_count, 1);
        s.evict(id).unwrap();
        assert_eq!(s.stats.parks, 1);
        assert_eq!(s.ram_count, 0);
        assert!(!s.index.entry(id).ram && s.index.entry(id).extra.file);
        assert!(s.disk.as_ref().unwrap().by_key.contains_key(&key));
        // a later entry leading with the first file's pages parks as its delta
        s.pool.ensure(slot, 8).unwrap();
        s.pool.slots[slot as usize].origin =
            Some(crate::session_pool::Origin { key, pages: 1 });
        let tail = [5i32, 6, 7, 8];
        let delta = s.save(slot, Box::new(Fake), &tail, 0, 0).unwrap().unwrap();
        s.evict(delta).unwrap();
        assert_eq!(s.stats.delta_parks, 1);
        let delta_key = s.index.entry(delta).key;
        let rec = s.disk.as_ref().unwrap().get(delta_key).unwrap();
        assert_ne!(rec.base, crate::session_disk::NONE);
        assert_eq!(rec.first_page, 1);
        // entries past a zero RAM budget are parked by the trim, which
        // keeps at least one
        s.pool.ensure(slot, 12).unwrap();
        let more = [5i32, 6, 7, 8];
        let a = s.save(slot, Box::new(Fake), &more, 0, 0).unwrap().unwrap();
        let other = [9i32, 10, 11, 12];
        let b = s.save(slot, Box::new(Fake), &other, 0, 0).unwrap().unwrap();
        assert_eq!(s.ram_count, 2);
        // `more` repeats the delta key and is now filed: promotion + trim
        // leaves RAM through the filed shortcut without a third park.
        assert_eq!(a, delta);
        s.policy.ram_bytes = 0;
        s.trim_ram(b).unwrap();
        assert_eq!(s.ram_count, 1);
        assert_eq!(s.stats.parks, 2);
        assert!(!s.index.entry(a).ram && s.index.entry(a).extra.file);
        let _ = (a, b);
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: a zero residency budget evicts one idle chat,
    /// and no budget set does nothing.
    #[test]
    fn a_zero_residency_budget_evicts_an_idle_chat() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let prompt = [1i32, 2, 3, 4];
        let d = s.digests(0, &prompt).to_vec();
        let id = s.index.insert(0, &prompt, &d, true, Extra::default()).id;
        let pg = s.pool.book.take_at(0).unwrap();
        s.index.entries[id as usize].extra.pages = vec![pg];
        s.link(id);
        s.ram_count = 1;
        assert_eq!(s.enforce().unwrap(), 0); // no budget: nothing
        s.policy.chats = Some(0);
        assert_eq!(s.enforce().unwrap(), 1);
        assert_eq!(s.stats.chat_evictions, 1);
        assert_eq!(s.ram_count, 0);
    }

    /// The port adds this walk: parked files are rebuilt into a fresh store's
    /// index on restart, newest clock last.
    #[test]
    fn a_restart_reconciles_the_parked_files() {
        use crate::session_disk::{Disk, Options};
        use crate::session_pool::{Layout, Pool};
        struct NoStore;
        impl PageStore for NoStore {
            fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> { Ok(0) }
            fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
            fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> { Ok(()) }
        }
        struct Fake;
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 { 0 }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> { Ok(Vec::new()) }
            fn release(&mut self) {}
        }
        let root = std::env::temp_dir().join(format!("tf-store-reconcile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let compat = [3u8; 16];
        {
            let fams: [crate::session_pool::Family; 0] = [];
            let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
            let disk = Disk::open(Options { root: &root_text, compat, world: 1, min_tokens: 0, ..Options::default() }).unwrap();
            let mut s = Store::new(pool, Policy::default()).with_tier(disk).with_pages(Box::new(NoStore));
            let slot = s.pool.new_slot(16).unwrap();
            s.pool.ensure(slot, 4).unwrap();
            let id = s.save(slot, Box::new(Fake), &[1, 2, 3, 4], 0, 0).unwrap().unwrap();
            s.evict(id).unwrap();
            s.pool.ensure(slot, 8).unwrap();
            let id = s.save(slot, Box::new(Fake), &[1, 2, 3, 4, 5, 6, 7, 8], 0, 0).unwrap().unwrap();
            s.evict(id).unwrap();
            assert_eq!(s.stats.parks, 2);
        }
        // the tier reopened: the files are indexed again
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let disk = Disk::open(Options { root: &root_text, compat, world: 1, min_tokens: 0, ..Options::default() }).unwrap();
        let mut s = Store::new(pool, Policy::default()).with_tier(disk).with_pages(Box::new(NoStore));
        assert_eq!(s.reconcile().unwrap(), 2);
        assert_eq!(s.index.entries.len(), 2);
        assert!(s.index.entries.iter().all(|e| e.extra.file));
        assert_eq!(s.clock, 2);
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: a stored prompt is found with its position,
    /// and a miss keeps its account.
    #[test]
    fn a_stored_prompt_is_found_and_a_miss_is_accounted() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        let prompt = [1i32, 2, 3, 4, 5, 6, 7, 8];
        let stored = [1i32, 2, 3, 4];
        let d = s.digests(0, &stored).to_vec();
        let id = s.index.insert(0, &stored, &d, false, Extra::default()).id;
        let hit = s.find(0, &prompt).unwrap();
        assert_eq!((hit.id, hit.ram, hit.pos), (id, false, 4));
        assert_eq!(s.last.reason, Reason::None);
        // the whole prompt is kept: a resume must leave a row to compute
        assert!(s.find(0, &stored).is_none());
        assert_eq!(s.last.reason, Reason::EndsInside);
        let other = [9i32, 9, 9, 9];
        assert!(s.find(0, &other).is_none());
        assert_eq!((s.last.reason, s.last.shared), (Reason::Cold, 0));
        // another tag never matches
        assert!(s.find(1, &prompt).is_none());
    }

    struct TierNoStore;

    impl PageStore for TierNoStore {
        fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> {
            Ok(0)
        }
        fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
    }

    struct ToggleStore {
        fail_read: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl PageStore for ToggleStore {
        fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> {
            if self.fail_read.get() {
                return Err(crate::session_pagestore::Error::Backend("injected park failure".to_string()));
            }
            Ok(())
        }
        fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> {
            Ok(1)
        }
        fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
    }

    struct TierBlob;

    impl Bounded for TierBlob {
        fn nbytes(&self) -> u64 {
            4
        }
        fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
            Ok(vec![OwnedBlob { name: "taps".into(), bytes: vec![9, 8, 7, 6] }])
        }
        fn release(&mut self) {}
    }

    fn tier_hex(key: &[u8; 16]) -> String {
        key.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn tier_state(s: &Store<'_>) -> String {
        let st = s.stats;
        let mut entries: Vec<String> = s
            .index
            .entries
            .iter()
            .filter(|e| e.live)
            .map(|e| {
                format!(
                    "{}:tag{}:pos{}:ram{}:file{}:job{}:cov{}:used{}",
                    tier_hex(&e.key),
                    e.tag,
                    e.pos,
                    e.ram,
                    e.extra.file,
                    e.extra.job.is_some(),
                    e.extra.covered_by,
                    e.extra.used
                )
            })
            .collect();
        entries.sort();
        let mut disk = Vec::new();
        if let Some(d) = s.disk.as_ref() {
            let mut recs: Vec<_> = d.by_key.iter().collect();
            recs.sort_by_key(|(k, _)| **k);
            for (k, &id) in recs {
                let r = &d.recs[id as usize];
                disk.push(format!(
                    "{}:base{}:first{}:npages{}:refs{}",
                    tier_hex(k),
                    r.base,
                    r.first_page,
                    r.npages,
                    r.refs
                ));
            }
        }
        let slots: Vec<String> = s
            .pool
            .slots
            .iter()
            .map(|sl| {
                format!(
                    "len{}:orig{}:{}",
                    sl.len,
                    sl.origin.map_or("-".to_string(), |o| tier_hex(&o.key)),
                    sl.origin.map_or(0, |o| o.pages)
                )
            })
            .collect();
        format!(
            "stats[saves{} dups{} hits_ram{} hits_disk{} parks{} deltas{} drops{} covered{} chats{}] clock{} ram{} entries[{}] disk[{}] slots[{}] pending{}",
            st.saves,
            st.dups,
            st.hits_ram,
            st.hits_disk,
            st.parks,
            st.delta_parks,
            st.drops,
            st.covered_drops,
            st.chat_evictions,
            s.clock,
            s.ram_count,
            entries.join(","),
            disk.join(","),
            slots.join(","),
            s.pending.len()
        )
    }

    fn tier_blob_sig(blobs: &[OwnedBlob]) -> String {
        blobs
            .iter()
            .map(|b| format!("{}:{:?}", b.name, b.bytes))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Runs the same save/park/delta-park/restore flow with inline I/O
    /// (`async_io = false`) and inline-deferred queued I/O (`async_io = true`)
    /// and records every observable state; the traces must match.
    fn tier_trace(async_io: bool) -> Vec<String> {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!(
            "tf-store-syncasync-{}-{}",
            std::process::id(),
            u8::from(async_io)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let mut trace = Vec::new();
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 7).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        if async_io {
            assert_eq!(s.pending.len(), 1);
            assert!(s.index.entry(a).extra.job.is_some());
            assert_eq!(s.stats.parks, 0);
            assert!(s.disk.as_ref().unwrap().by_key.is_empty());
        } else {
            assert!(s.pending.is_empty());
            assert_eq!(s.stats.parks, 1);
        }
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        assert!(s.index.entry(a).extra.job.is_none());
        trace.push(format!("park-a {}", tier_state(&s)));

        // a second entry leading with A's page parks as A's delta
        s.pool.ensure(slot, 8).unwrap();
        s.pool.slots[slot as usize].origin =
            Some(crate::session_pool::Origin { key: key_a, pages: 1 });
        let b = s.save(slot, Box::new(TierBlob), &[5, 6, 7, 8], 0, 7).unwrap().unwrap();
        let key_b = s.index.entry(b).key;
        s.evict(b).unwrap();
        if async_io {
            assert_eq!(s.pending.len(), 1);
            assert_eq!(s.stats.parks, 1);
            assert_eq!(s.disk.as_ref().unwrap().get(key_a).unwrap().refs, 1);
        }
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        trace.push(format!("delta-b {}", tier_state(&s)));

        // restore A through settle(job): queued and removed by token when async
        let target = s.pool.new_slot(32).unwrap();
        let job = s.begin_restore(a, target).unwrap();
        if async_io {
            assert_ne!(job.token, 0);
            assert_eq!(s.pending.len(), 1);
            assert_eq!(s.pending[0].job.kind, crate::session_jobs::Kind::Restore);
        } else {
            assert_eq!(job.token, 0);
            assert!(s.pending.is_empty());
        }
        let got = s.settle(job).unwrap().unwrap();
        assert!(s.pending.is_empty());
        trace.push(format!("restore-a {} {}", tier_blob_sig(&got.blobs), tier_state(&s)));

        // restore B through settle(job) as well
        let target_b = s.pool.new_slot(32).unwrap();
        let job_b = s.begin_restore(b, target_b).unwrap();
        if async_io {
            assert_ne!(job_b.token, 0);
            assert_eq!(s.pending.len(), 1);
        }
        let got_b = s.settle(job_b).unwrap().unwrap();
        assert!(s.pending.is_empty());
        trace.push(format!("restore-b {} {}", tier_blob_sig(&got_b.blobs), tier_state(&s)));
        assert_eq!(s.index.entry(b).key, key_b);

        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
        trace
    }

    /// The port adds this walk: sync and inline-deferred async runs of the
    /// same park/delta/restore flow produce identical traces and results.
    #[test]
    fn sync_and_async_inline_deferred_tier_traces_match() {
        let sync = tier_trace(false);
        let deferred = tier_trace(true);
        assert_eq!(sync, deferred);
        assert_eq!(sync.len(), 4);
    }

    /// The port adds this walk: a queued park's write failure clears its entry
    /// mark, releases the delta base hold and leaves the entry parkable again.
    #[test]
    fn deferred_park_failure_rolls_back_base_hold_and_retries() {
        let fams = [crate::session_pool::Family { name: "comp", ratio: 1, row_bytes: 4, split: false }];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            32,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-park-rollback-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let fail = std::rc::Rc::new(std::cell::Cell::new(false));
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(ToggleStore { fail_read: std::rc::Rc::clone(&fail) }));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        assert_eq!(s.pending.len(), 1);
        s.settle_all().unwrap();
        assert_eq!(s.stats.parks, 1);
        assert_eq!(s.disk.as_ref().unwrap().get(key_a).unwrap().refs, 0);

        s.pool.ensure(slot, 8).unwrap();
        s.pool.slots[slot as usize].origin =
            Some(crate::session_pool::Origin { key: key_a, pages: 1 });
        let b = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4, 5, 6, 7, 8], 0, 1).unwrap().unwrap();
        let key_b = s.index.entry(b).key;
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.index.entry(b).extra.job, Some(s.pending[0].token));
        assert_eq!(s.disk.as_ref().unwrap().get(key_a).unwrap().refs, 1);
        assert_eq!(s.stats.parks, 1);

        fail.set(true);
        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::Disk(_)), "unexpected error: {err}");
        assert!(s.pending.is_empty());
        let eb = s.index.entry(b);
        assert!(eb.ram && !eb.extra.file);
        assert_eq!(eb.extra.job, None);
        assert_eq!(s.disk.as_ref().unwrap().get(key_a).unwrap().refs, 0);
        assert_eq!(s.stats.parks, 1);
        assert_eq!(s.disk.as_ref().unwrap().by_key.len(), 1);
        assert!(!s.disk.as_ref().unwrap().by_key.contains_key(&key_b));

        fail.set(false);
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.stats.parks, 2);
        assert_eq!(s.stats.delta_parks, 1);
        let eb = s.index.entry(b);
        assert!(!eb.ram && eb.extra.file);
        assert_eq!(eb.extra.job, None);
        let d = s.disk.as_ref().unwrap();
        assert_eq!(d.get(key_a).unwrap().refs, 1);
        let rb = d.get(key_b).unwrap();
        assert_ne!(rb.base, crate::session_disk::NONE);
        assert_eq!(rb.first_page, 1);
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: queued jobs drain in submission order,
    /// `settle_all` settles a restore into its slot, a corrupt restore fails
    /// with the slot truncated and leaves later jobs pending for the next drain.
    #[test]
    fn queued_jobs_drain_in_order_and_restore_failure_rolls_back() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-drain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        assert_eq!(s.stats.parks, 1);
        assert!(s.pending.is_empty());

        // a queued restore drains successfully through settle_all
        let target = s.pool.new_slot(16).unwrap();
        let restore = s.begin_restore(a, target).unwrap();
        assert_ne!(restore.token, 0);
        assert_eq!(s.pending.len(), 1);
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.stats.hits_disk, 1);
        assert_eq!(s.pool.slot(target).len, 1);
        assert_eq!(
            s.pool.slot(target).origin,
            Some(crate::session_pool::Origin { key: key_a, pages: 1 })
        );

        // remove A's file: the next restore job fails at read time
        let path = s.disk.as_ref().unwrap().dir.path().join(crate::session_disk::Disk::file_name(key_a, "tfs"));
        std::fs::remove_file(path).unwrap();
        let target2 = s.pool.new_slot(16).unwrap();
        let stale = s.begin_restore(a, target2).unwrap();
        assert_ne!(stale.token, 0);
        let slot_e = s.pool.new_slot(16).unwrap();
        s.pool.ensure(slot_e, 4).unwrap();
        let e = s.save(slot_e, Box::new(TierBlob), &[5, 6, 7, 8], 0, 1).unwrap().unwrap();
        s.evict(e).unwrap();
        assert_eq!(s.pending.len(), 2);
        assert_eq!(
            s.pending.iter().map(|p| p.job.kind).collect::<Vec<_>>(),
            [crate::session_jobs::Kind::Restore, crate::session_jobs::Kind::Park]
        );
        let park_token = s.pending[1].token;
        assert_eq!(s.index.entry(e).extra.job, Some(park_token));

        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::Disk(_)), "unexpected error: {err}");
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.pending[0].token, park_token);
        assert_eq!(s.pending[0].job.kind, crate::session_jobs::Kind::Park);
        assert_eq!(s.pool.slot(target2).len, 0);
        assert_eq!(s.pool.slot(target2).capacity, 16);
        assert!(s.index.entry(a).extra.file);
        assert_eq!(s.stats.hits_disk, 1);
        assert_eq!(s.stats.parks, 1);
        // the stale restore handle is no longer pending
        assert!(matches!(
            s.settle(stale),
            Err(TierRestoreError::NotPending)
        ));

        // the next drain settles the park left behind by the failed restore
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.stats.parks, 2);
        assert_eq!(s.index.entry(e).extra.job, None);
        assert!(!s.index.entry(e).ram && s.index.entry(e).extra.file);
        assert!(s.settle_all().is_ok());
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: `deinit` discards queued parks and restores,
    /// clears entry job marks and drops pending payloads without running I/O.
    #[test]
    fn deinit_cleans_pending_jobs() {
        let fams: [crate::session_pool::Family; 0] = [];
        let root = std::env::temp_dir().join(format!("tf-store-deinit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        s.evict(a).unwrap();
        assert_eq!(s.pending.len(), 1);
        assert!(s.index.entry(a).extra.job.is_some());
        s.deinit();
        assert!(s.pending.is_empty());
        assert_eq!(s.index.entry(a).extra.job, None);
        assert!(!s.index.entry(a).extra.file);
        assert!(s.disk.is_none());
        std::fs::remove_dir_all(&root).unwrap();

        // pending restore payloads are discarded too
        let root = std::env::temp_dir().join(format!("tf-store-deinit-r-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        let target = s.pool.new_slot(16).unwrap();
        s.pool.reserve(target, Some(4));
        let restore = s.begin_restore(a, target).unwrap();
        assert_ne!(restore.token, 0);
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.index.entry(a).extra.job, Some(restore.token));
        assert_eq!(s.pool.slot(target).len, 1);
        s.deinit();
        assert!(s.pending.is_empty());
        assert!(s.index.entry(a).extra.file);
        assert_eq!(s.index.entry(a).extra.job, None);
        let sl = s.pool.slot(target);
        assert_eq!(sl.len, 0);
        assert_eq!(sl.capacity, 16);
        assert_eq!(sl.origin, None);
        assert_eq!(sl.quota, None);
        assert!(sl.mapped().is_empty());
        assert_eq!(s.stats.hits_disk, 0);
        assert!(s.pool.book.reserved.iter().all(|&r| r == 0));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: `begin_restore` refuses a store without a
    /// page store before mapping or reserving anything in the slot.
    #[test]
    fn begin_restore_without_pages_refuses_before_mapping_the_slot() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-no-pages-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        assert!(s.index.entry(a).extra.file && !s.index.entry(a).ram);
        assert!(s.index.entry(a).extra.job.is_none());

        let target = s.pool.new_slot(16).unwrap();
        s.pool.reserve(target, Some(4));
        s.pages = None;
        let err = s.begin_restore(a, target).unwrap_err();
        assert!(matches!(err, TierRestoreError::NoPages), "unexpected error: {err}");
        let sl = s.pool.slot(target);
        assert_eq!(sl.len, 0);
        assert_eq!(sl.capacity, 16);
        assert_eq!(sl.origin, None);
        assert_eq!(sl.quota, Some(4));
        assert!(sl.mapped().is_empty());
        assert!(s.pending.is_empty());
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 0);
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: early restore settle failures (empty extents,
    /// missing page store, missing disk) truncate the mapped slot back to
    /// empty with its reservation kept, clear the entry mark and leave no
    /// partial stats; a later retry succeeds.
    #[test]
    fn early_restore_settle_failures_truncate_slot_clear_mark_and_keep_reservation() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-early-restore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        assert_eq!(s.stats.parks, 1);
        assert_eq!(s.stats.hits_disk, 0);

        // empty extents: invariant-free rollback still frees the slot
        let t1 = s.pool.new_slot(16).unwrap();
        s.pool.reserve(t1, Some(4));
        let j1 = s.begin_restore(a, t1).unwrap();
        assert_ne!(j1.token, 0);
        assert_eq!(s.pool.slot(t1).len, 1);
        assert_eq!(s.index.entry(a).extra.job, Some(j1.token));
        match s.pending[0].job.task.as_mut() {
            Some(Task::Restore(task)) => task.extents.clear(),
            _ => panic!("pending restore task"),
        }
        let err = s.settle_all().unwrap_err();
        assert!(
            matches!(err, TierRestoreError::Disk(crate::session_disk::Error::BadHeader)),
            "unexpected error: {err}"
        );
        let sl = s.pool.slot(t1);
        assert_eq!((sl.len, sl.capacity, sl.quota, sl.origin), (0, 16, Some(4), None));
        assert!(sl.mapped().is_empty());
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 0);
        assert!(s.pending.is_empty());
        assert!(matches!(s.settle(j1), Err(TierRestoreError::NotPending)));

        // missing page store: slot truncated, mark cleared, reservation kept
        let t2 = s.pool.new_slot(16).unwrap();
        s.pool.reserve(t2, Some(4));
        let j2 = s.begin_restore(a, t2).unwrap();
        assert_eq!(s.pool.slot(t2).len, 1);
        assert_eq!(s.index.entry(a).extra.job, Some(j2.token));
        let pages = s.pages.take();
        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::NoPages), "unexpected error: {err}");
        s.pages = pages;
        let sl = s.pool.slot(t2);
        assert_eq!((sl.len, sl.capacity, sl.quota, sl.origin), (0, 16, Some(4), None));
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 0);
        assert!(s.pending.is_empty());

        // missing disk: slot truncated, mark cleared
        let t3 = s.pool.new_slot(16).unwrap();
        s.pool.reserve(t3, Some(4));
        let j3 = s.begin_restore(a, t3).unwrap();
        assert_eq!(s.pool.slot(t3).len, 1);
        assert_eq!(s.index.entry(a).extra.job, Some(j3.token));
        let disk = s.disk.take();
        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::NoDisk), "unexpected error: {err}");
        s.disk = disk;
        let sl = s.pool.slot(t3);
        assert_eq!((sl.len, sl.capacity, sl.quota, sl.origin), (0, 16, Some(4), None));
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 0);
        assert!(s.pending.is_empty());

        // after the rollbacks the same entry and slot restore cleanly
        let j4 = s.begin_restore(a, t3).unwrap();
        assert_ne!(j4.token, 0);
        s.settle_all().unwrap();
        assert_eq!(s.pool.slot(t3).len, 1);
        assert_eq!(s.pool.slot(t3).origin, Some(crate::session_pool::Origin { key: key_a, pages: 1 }));
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 1);
        assert!(matches!(s.settle(j4), Err(TierRestoreError::NotPending)));
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: a queued park and a queued restore both mark
    /// the entry busy and drop/forget refuse with Busy without removing,
    /// reusing or mutating it; settling clears the mark and succeeds.
    #[test]
    fn drop_and_forget_refuse_entries_busy_with_queued_park_or_restore() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-busy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        assert_eq!(s.pending.len(), 1);
        let park_token = s.pending[0].token;
        assert_eq!(s.index.entry(a).extra.job, Some(park_token));
        assert!(matches!(s.drop(a), Err(DropError::Busy)));
        assert!(matches!(s.forget(a), Err(ForgetError::Busy)));
        assert_eq!(s.stats.drops, 0);
        assert_eq!(s.disk.as_ref().unwrap().stats.bad, 0);
        assert_eq!(s.index.entry(a).extra.job, Some(park_token));
        assert!(s.index.entry(a).ram && s.index.entry(a).live);
        assert_eq!(s.pending.len(), 1);
        // evict is a no-op on a busy entry too
        s.evict(a).unwrap();
        assert_eq!(s.pending.len(), 1);
        s.settle_all().unwrap();
        assert!(s.index.entry(a).live && !s.index.entry(a).ram && s.index.entry(a).extra.file);
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.parks, 1);

        // queued restore of the filed entry marks it busy as well
        let target = s.pool.new_slot(16).unwrap();
        s.pool.reserve(target, Some(4));
        let restore = s.begin_restore(a, target).unwrap();
        assert_ne!(restore.token, 0);
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.index.entry(a).extra.job, Some(restore.token));
        assert!(matches!(s.drop(a), Err(DropError::Busy)));
        assert!(matches!(s.forget(a), Err(ForgetError::Busy)));
        assert_eq!(s.stats.drops, 0);
        assert_eq!(s.disk.as_ref().unwrap().stats.bad, 0);
        assert_eq!(s.index.entry(a).extra.job, Some(restore.token));
        assert!(s.index.entry(a).live && s.index.entry(a).extra.file);
        assert_eq!(s.index.entry(a).key, key_a);
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.pool.slot(target).len, 1);
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 1);
        assert_eq!(s.pool.slot(target).len, 1);
        assert_eq!(s.pool.slot(target).origin, Some(crate::session_pool::Origin { key: key_a, pages: 1 }));
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: a queued delta park holds the exact base disk
    /// record id, releases that record even when the key no longer maps to it
    /// on failure, and a retry re-holds/releases/re-registers with balanced
    /// refs (no double release or leak).
    #[test]
    fn base_hold_releases_the_exact_record_once_and_retries_balanced() {
        let fams = [crate::session_pool::Family { name: "comp", ratio: 1, row_bytes: 4, split: false }];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            32,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-base-hold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let fail = std::rc::Rc::new(std::cell::Cell::new(false));
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(ToggleStore { fail_read: std::rc::Rc::clone(&fail) }));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        assert_eq!(s.disk.as_ref().unwrap().get(key_a).unwrap().refs, 0);
        let rec_a = s.disk.as_ref().unwrap().by_key.get(&key_a).copied().unwrap();

        s.pool.ensure(slot, 8).unwrap();
        s.pool.slots[slot as usize].origin = Some(crate::session_pool::Origin { key: key_a, pages: 1 });
        let b = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4, 5, 6, 7, 8], 0, 1).unwrap().unwrap();
        let key_b = s.index.entry(b).key;
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        let token = s.pending[0].token;
        assert_eq!(s.index.entry(b).extra.job, Some(token));
        assert_eq!(s.pending[0].job.base_hold, Some(rec_a));
        match s.pending[0].job.task.as_ref() {
            Some(Task::Park(task)) => {
                assert_eq!(task.base, Some(key_a));
                assert_eq!(task.base_hold, Some(rec_a));
            }
            _ => panic!("pending park task"),
        }
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 1);

        // simulate a stale key lookup: the held record is still live by id
        let removed = s.disk.as_mut().unwrap().by_key.remove(&key_a);
        assert_eq!(removed, Some(rec_a));
        assert!(s.disk.as_ref().unwrap().get(key_a).is_none());
        fail.set(true);
        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::Disk(_)), "unexpected error: {err}");
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 0);
        assert!(s.disk.as_ref().unwrap().recs[rec_a as usize].live);
        assert_eq!(s.index.entry(b).extra.job, None);
        assert!(s.index.entry(b).ram && !s.index.entry(b).extra.file);
        assert_eq!(s.stats.parks, 1);
        assert_eq!(s.stats.delta_parks, 0);
        assert!(s.pending.is_empty());
        assert!(!s.disk.as_ref().unwrap().by_key.contains_key(&key_b));

        // restore the key mapping and retry: one hold, one release, one ref
        s.disk.as_mut().unwrap().by_key.insert(key_a, rec_a);
        fail.set(false);
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 1);
        assert_eq!(s.index.entry(b).extra.job, Some(s.pending[0].token));
        s.settle_all().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.stats.parks, 2);
        assert_eq!(s.stats.delta_parks, 1);
        assert_eq!(s.index.entry(b).extra.job, None);
        assert!(!s.index.entry(b).ram && s.index.entry(b).extra.file);
        let d = s.disk.as_ref().unwrap();
        assert_eq!(d.recs[rec_a as usize].refs, 1);
        let rb = d.get(key_b).unwrap();
        assert_ne!(rb.base, crate::session_disk::NONE);
        assert_eq!(rb.first_page, 1);
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: a pending park/restore whose task payload is
    /// invariant-broken (task removed or entry identity corrupted) refuses
    /// with a clear error but still releases its exact base hold, clears its
    /// entry mark and truncates a restore's mapped slot, so retries work.
    #[test]
    fn task_mismatch_does_not_strand_marks_holds_or_mapped_slots() {
        let fams = [crate::session_pool::Family { name: "comp", ratio: 1, row_bytes: 4, split: false }];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            32,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-mismatch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        let rec_a = s.disk.as_ref().unwrap().by_key.get(&key_a).copied().unwrap();

        // a delta park whose task is lost: job-level base hold still releases
        s.pool.ensure(slot, 8).unwrap();
        s.pool.slots[slot as usize].origin = Some(crate::session_pool::Origin { key: key_a, pages: 1 });
        let b = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4, 5, 6, 7, 8], 0, 1).unwrap().unwrap();
        let key_b = s.index.entry(b).key;
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        let token = s.pending[0].token;
        assert_eq!(s.index.entry(b).extra.job, Some(token));
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 1);
        s.pending[0].job.task = None;
        let err = s.settle_all().unwrap_err();
        assert!(
            matches!(err, TierRestoreError::Disk(crate::session_disk::Error::BadHeader)),
            "unexpected error: {err}"
        );
        assert!(s.pending.is_empty());
        assert_eq!(s.index.entry(b).extra.job, None);
        assert!(s.index.entry(b).live && s.index.entry(b).ram && !s.index.entry(b).extra.file);
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 0);
        assert_eq!(s.stats.parks, 1);
        assert!(!s.disk.as_ref().unwrap().by_key.contains_key(&key_b));

        // a corrupted key/pos in a queued park task also clears its own mark
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 1);
        match s.pending[0].job.task.as_mut() {
            Some(Task::Park(task)) => task.key = [0x5a; 16],
            _ => panic!("pending park task"),
        }
        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::StaleEntry), "unexpected error: {err}");
        assert!(s.pending.is_empty());
        assert_eq!(s.index.entry(b).extra.job, None);
        assert!(s.index.entry(b).live && s.index.entry(b).ram);
        assert_eq!(s.disk.as_ref().unwrap().recs[rec_a as usize].refs, 0);
        assert_eq!(s.stats.parks, 1);

        // retry parks B as A's delta cleanly
        s.evict(b).unwrap();
        assert_eq!(s.pending.len(), 1);
        s.settle_all().unwrap();
        assert_eq!(s.stats.parks, 2);
        assert_eq!(s.stats.delta_parks, 1);
        let d = s.disk.as_ref().unwrap();
        assert_eq!(d.recs[rec_a as usize].refs, 1);
        assert_eq!(d.get(key_b).unwrap().first_page, 1);
        assert_eq!(s.index.entry(b).extra.job, None);

        // a restore with a broken task truncates its slot and clears the mark
        let target = s.pool.new_slot(16).unwrap();
        s.pool.reserve(target, Some(4));
        let restore = s.begin_restore(a, target).unwrap();
        assert_ne!(restore.token, 0);
        assert_eq!(s.pool.slot(target).len, 1);
        assert_eq!(s.index.entry(a).extra.job, Some(restore.token));
        s.pending[0].job.task = None;
        let err = s.settle_all().unwrap_err();
        assert!(
            matches!(err, TierRestoreError::Disk(crate::session_disk::Error::BadHeader)),
            "unexpected error: {err}"
        );
        assert!(s.pending.is_empty());
        let sl = s.pool.slot(target);
        assert_eq!((sl.len, sl.quota, sl.origin), (0, Some(4), None));
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 0);
        assert!(s.index.entry(a).live && s.index.entry(a).extra.file);

        // retry the restore cleanly
        let retry = s.begin_restore(a, target).unwrap();
        assert_ne!(retry.token, 0);
        s.settle_all().unwrap();
        assert_eq!(s.pool.slot(target).len, 1);
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.stats.hits_disk, 1);
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The port adds this walk: under `async_io` a restore handle is
    /// validated against the queued payload on settle; mutated fields or a
    /// zeroed token refuse with HandleMismatch and leave the job pending,
    /// cloning shares the token and only the first settle consumes it, and a
    /// stale entry/key is refused without touching stats.
    #[test]
    fn async_restore_handle_mutation_and_clones_are_validated() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-handle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let a = s.save(slot, Box::new(TierBlob), &[1, 2, 3, 4], 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        let target = s.pool.new_slot(16).unwrap();
        s.pool.reserve(target, Some(4));
        let handle = s.begin_restore(a, target).unwrap();
        assert_ne!(handle.token, 0);
        assert_eq!(s.pending.len(), 1);

        // each handle-visible field mismatch refuses and leaves the job queued
        let mut wrong_slot = handle.clone();
        wrong_slot.slot = s.pool.new_slot(16).unwrap();
        assert!(matches!(s.settle(wrong_slot), Err(TierRestoreError::HandleMismatch)));
        let mut wrong_entry = handle.clone();
        wrong_entry.entry = a + 1;
        assert!(matches!(s.settle(wrong_entry), Err(TierRestoreError::HandleMismatch)));
        let mut wrong_extents = handle.clone();
        wrong_extents.extents[0].hi += 1;
        assert!(matches!(s.settle(wrong_extents), Err(TierRestoreError::HandleMismatch)));
        let mut wrong_lists = handle.clone();
        wrong_lists.lists.push(Vec::new());
        assert!(matches!(s.settle(wrong_lists), Err(TierRestoreError::HandleMismatch)));
        let mut no_token = handle.clone();
        no_token.token = 0;
        assert!(matches!(s.settle(no_token), Err(TierRestoreError::HandleMismatch)));
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.stats.hits_disk, 0);
        assert_eq!(s.index.entry(a).extra.job, Some(handle.token));
        assert_eq!(s.pool.slot(target).len, 1);

        // a clone shares the token; the first settle consumes it, the second
        // refuses as not pending
        let clone = handle.clone();
        let got = s.settle(clone).unwrap().unwrap();
        assert_eq!(got.blobs, vec![OwnedBlob { name: "taps".into(), bytes: vec![9, 8, 7, 6] }]);
        assert!(s.pending.is_empty());
        assert_eq!(s.pool.slot(target).len, 1);
        assert_eq!(s.stats.hits_disk, 1);
        assert_eq!(s.index.entry(a).extra.job, None);
        assert_eq!(s.pool.slot(target).origin, Some(crate::session_pool::Origin { key: key_a, pages: 1 }));
        assert!(matches!(s.settle(handle), Err(TierRestoreError::NotPending)));

        // a queued restore of a stale entry id refuses without stats/slot
        // mutation beyond freeing the slot and clearing its own mark
        let target2 = s.pool.new_slot(16).unwrap();
        let stale = s.begin_restore(a, target2).unwrap();
        assert_ne!(stale.token, 0);
        // simulate the id becoming stale by changing the entry's key under it
        let old_key = s.index.entries[a as usize].key;
        s.index.entries[a as usize].key = [0x33; 16];
        let err = s.settle_all().unwrap_err();
        assert!(matches!(err, TierRestoreError::StaleEntry), "unexpected error: {err}");
        assert_eq!(s.stats.hits_disk, 1);
        assert_eq!(s.pool.slot(target2).len, 0);
        assert_eq!(s.pool.slot(target2).origin, None);
        assert_eq!(s.index.entry(a).extra.job, None);
        s.index.entries[a as usize].key = old_key;
        assert!(matches!(s.settle(stale), Err(TierRestoreError::NotPending)));
        drop(s);
        std::fs::remove_dir_all(&root).unwrap();
    }

    struct FenceToggleStore {
        fail_fence: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl PageStore for FenceToggleStore {
        fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> {
            if self.fail_fence.get() {
                return Err(crate::session_pagestore::Error::Backend(
                    "injected fence failure".to_string(),
                ));
            }
            Ok(1)
        }
        fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
    }

    struct CountBounded {
        nbytes: u64,
        released: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl Bounded for CountBounded {
        fn nbytes(&self) -> u64 {
            self.nbytes
        }
        fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
            Ok(Vec::new())
        }
        fn release(&mut self) {
            self.released.set(self.released.get() + 1);
        }
    }

    fn cleanup_tier_dir(root: &std::path::Path) {
        drop(std::fs::remove_dir_all(root));
    }

    /// Mirrors upstream `store_ram.zig:43-64` / `store_failure_test.zig`
    /// ownership rollback, adapted to a failing PageStore fence (no
    /// FailingAllocator): a new publication whose `trim_ram` eviction fails
    /// unpublishes itself, restores the previous LRU/budget state, releases
    /// its bounded state (Rust owns the consumed Box), and decrements saves.
    #[test]
    fn save_rolls_back_new_publication_when_policy_trim_fails() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-save-rollback-trim-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let fail = std::rc::Rc::new(std::cell::Cell::new(true));
        let mut s = Store::new(pool, Policy { ram_bytes: 0, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(FenceToggleStore { fail_fence: std::rc::Rc::clone(&fail) }));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 8).unwrap();
        let rel_a = std::rc::Rc::new(std::cell::Cell::new(0));
        let rel_b = std::rc::Rc::new(std::cell::Cell::new(0));
        let a = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_a) }),
                &[1, 2, 3, 4],
                0,
                1,
            )
            .unwrap()
            .unwrap();
        assert_eq!((s.ram_count, s.bounded_total, s.stats.saves), (1, 4, 1));
        let err = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_b) }),
                &[5, 6, 7, 8],
                0,
                1,
            )
            .unwrap_err();
        assert!(matches!(err, SaveError::Disk(_)), "unexpected error: {err}");
        assert_eq!((s.ram_count, s.bounded_total, s.stats.saves), (1, 4, 1));
        assert_eq!((s.stats.parks, s.stats.delta_parks), (0, 0));
        assert_eq!((s.oldest, s.newest), (a, a));
        assert!(s.index.entry(a).live && s.index.entry(a).ram);
        assert!(s.index.entry(a).extra.bounded.is_some());
        assert_eq!(s.index.entries.iter().filter(|e| e.live).count(), 1);
        assert!(s.pending.is_empty());
        assert_eq!(s.stats.saves, 1);
        assert_eq!(rel_a.get(), 0);
        // The consumed publication's bounded state is released exactly once.
        assert_eq!(rel_b.get(), 1);
        assert!(s.disk.as_ref().unwrap().by_key.is_empty());
        for (pg, (&refs, &slot_refs)) in s
            .pool
            .book
            .refs
            .iter()
            .zip(s.pool.book.slot_refs.iter())
            .enumerate()
        {
            if pg != s.pool.book.null_page as usize {
                let entry_holds = u16::from(s.index.entry(a).extra.pages.contains(&(pg as u32)));
                assert_eq!(refs, slot_refs + entry_holds, "page {pg}");
            }
        }
        drop(s);
        cleanup_tier_dir(&root);
    }

    /// Mirrors upstream `store_ram.zig:43-64` and `store_residency_test.zig`:
    /// a failed promotion of an existing filed entry under RAM trim policy
    /// restores its previous Extra identity and file flag from the Disk
    /// registry, keeps the non-RAM entry alive, and leaves the failed
    /// publication's new bounded state released.
    #[test]
    fn save_rolls_back_promotion_when_policy_trim_fails() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-save-rollback-promo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let fail = std::rc::Rc::new(std::cell::Cell::new(false));
        let mut s = Store::new(pool, Policy::default())
            .with_tier(disk)
            .with_pages(Box::new(FenceToggleStore { fail_fence: std::rc::Rc::clone(&fail) }));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 8).unwrap();
        let ids_e = [1i32, 2, 3, 4];
        let e = s.save(slot, Box::new(TierBlob), &ids_e, 0, 7).unwrap().unwrap();
        let key_e = s.index.entry(e).key;
        s.evict(e).unwrap();
        assert_eq!(s.stats.parks, 1);
        assert!(s.disk.as_ref().unwrap().get(key_e).is_some());
        let rec_e = s.disk.as_ref().unwrap().by_key.get(&key_e).copied().unwrap();
        let disk_used = s.disk.as_ref().unwrap().used;
        let prev_used = s.index.entry(e).extra.used;
        let prev_kind = s.index.entry(e).extra.kind;
        assert!(!s.index.entry(e).ram && s.index.entry(e).extra.file);
        let olds = [9i32, 10, 11, 12];
        let rel_old = std::rc::Rc::new(std::cell::Cell::new(0));
        let old = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_old) }),
                &olds,
                0,
                1,
            )
            .unwrap()
            .unwrap();
        assert_eq!((s.ram_count, s.bounded_total, s.stats.saves), (1, 4, 2));
        fail.set(true);
        s.policy.ram_bytes = 0;
        let rel_new = std::rc::Rc::new(std::cell::Cell::new(0));
        let err = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_new) }),
                &ids_e,
                0,
                23,
            )
            .unwrap_err();
        assert!(matches!(err, SaveError::Disk(_)), "unexpected error: {err}");
        assert_eq!((s.ram_count, s.bounded_total, s.stats.saves), (1, 4, 2));
        assert_eq!((s.oldest, s.newest), (old, old));
        assert_eq!(s.stats.parks, 1);
        let ee = s.index.entry(e);
        assert!(ee.live && !ee.ram && ee.extra.file);
        assert_eq!(ee.key, key_e);
        assert_eq!((ee.extra.kind, ee.extra.used), (prev_kind, prev_used));
        assert!(ee.extra.pages.is_empty() && ee.extra.bounded.is_none());
        let eo = s.index.entry(old);
        assert!(eo.live && eo.ram && eo.extra.bounded.is_some());
        assert_eq!(rel_old.get(), 0);
        assert_eq!(rel_new.get(), 1);
        assert!(s.pending.is_empty());
        let d = s.disk.as_ref().unwrap();
        assert_eq!(d.by_key.len(), 1);
        assert_eq!(d.by_key.get(&key_e).copied(), Some(rec_e));
        assert_eq!(d.used, disk_used);
        assert_eq!(d.recs[rec_e as usize].refs, 0);
        drop(s);
        cleanup_tier_dir(&root);
    }

    /// Mirrors upstream `store_ram.zig:43-64` with a no-pages store and a
    /// `chats` budget: the post-publication `enforce` evicts an idle chat,
    /// its park fails before queueing (no page store), and the new publication
    /// rolls back with its bounded state released.
    #[test]
    fn save_rolls_back_new_publication_when_chats_enforce_fails_without_pages() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-save-rollback-chats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { chats: Some(0), ..Policy::default() })
            .with_tier(disk);
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 8).unwrap();
        let rel_a = std::rc::Rc::new(std::cell::Cell::new(0));
        let rel_b = std::rc::Rc::new(std::cell::Cell::new(0));
        let a = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_a) }),
                &[1, 2, 3, 4],
                0,
                1,
            )
            .unwrap()
            .unwrap();
        // Make the first entry an idle leaf (no slot maps its first page),
        // then map a fresh slot page for the second publication.
        s.pool.release_all(slot).unwrap();
        s.pool.ensure(slot, 8).unwrap();
        let err = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_b) }),
                &[5, 6, 7, 8],
                0,
                1,
            )
            .unwrap_err();
        assert!(matches!(err, SaveError::Disk(_)), "unexpected error: {err}");
        assert_eq!((s.ram_count, s.bounded_total, s.stats.saves), (1, 4, 1));
        assert_eq!((s.stats.chat_evictions, s.stats.parks), (0, 0));
        assert_eq!((s.oldest, s.newest), (a, a));
        assert_eq!(s.index.entries.iter().filter(|e| e.live).count(), 1);
        assert!(s.index.entry(a).live && s.index.entry(a).ram);
        assert_eq!(rel_a.get(), 0);
        assert_eq!(rel_b.get(), 1);
        assert!(s.pending.is_empty());
        assert!(s.disk.as_ref().unwrap().by_key.is_empty());
        drop(s);
        cleanup_tier_dir(&root);
    }

    /// Mirrors upstream `store_test.zig` split-parking refusal: in a split
    /// world (>1) a park with no bounded logical charge refuses
    /// `MissingLogicalCharge` before queueing or marking busy, stays in RAM,
    /// and a later retry with a logical charge succeeds through begin_park +
    /// settle_park (the public park handle).
    #[test]
    fn split_world_park_refuses_missing_logical_charge_then_retries() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            32,
            2,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-missing-logical-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 2,
            rank: 0,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy::default())
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 12).unwrap();
        let ids = [1i32, 2, 3, 4, 5, 6, 7, 8, 9];
        let id = s.save(slot, Box::new(TierBlob), &ids, 0, 1).unwrap().unwrap();
        let err = s.begin_park(id).unwrap_err();
        assert!(
            matches!(err, crate::session_disk::Error::MissingLogicalCharge),
            "unexpected error: {err}"
        );
        assert!(s.index.entry(id).ram);
        assert_eq!(s.index.entry(id).extra.job, None);
        assert!(s.pending.is_empty());
        assert_eq!(s.stats.parks, 0);
        assert!(s.disk.as_ref().unwrap().by_key.is_empty());
        // Supply the split logical charge; while busy begin_park refuses
        // NotParkable, then the public park handle settles it.
        s.index.entries[id as usize].extra.bounded = Some(std::rc::Rc::new(
            std::cell::RefCell::new(Box::new(SplitLogicalBounded { logical: Some(3000) }) as Box<dyn Bounded>),
        ));
        let token = s.begin_park(id).unwrap().unwrap();
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.index.entry(id).extra.job, Some(token));
        assert!(matches!(
            s.begin_park(id),
            Err(crate::session_disk::Error::NotParkable)
        ));
        s.settle_park(token).unwrap();
        assert!(s.pending.is_empty());
        assert!(!s.index.entry(id).ram && s.index.entry(id).extra.file);
        assert_eq!(s.index.entry(id).extra.job, None);
        assert_eq!(s.stats.parks, 1);
        assert!(matches!(
            s.settle_park(token),
            Err(TierRestoreError::NotPending)
        ));
        assert!(matches!(
            s.settle_park(0),
            Err(TierRestoreError::NotPending)
        ));
        assert!(matches!(
            s.begin_park(id),
            Err(crate::session_disk::Error::NotParkable)
        ));
        drop(s);
        cleanup_tier_dir(&root);
    }

    struct SplitLogicalBounded {
        logical: Option<u64>,
    }

    impl Bounded for SplitLogicalBounded {
        fn nbytes(&self) -> u64 {
            4
        }
        fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
            Ok(Vec::new())
        }
        fn release(&mut self) {}
        fn logical_bytes(&self) -> Option<u64> {
            self.logical
        }
    }

    /// Mirrors upstream `store.zig:276-279`: a re-saved entry whose file is
    /// already registered leaves RAM without writing again, counting a park
    /// or duplicating the Disk record; restore then re-save and evict keep one
    /// by_key record, unchanged disk/entry `used`, unchanged park stats and
    /// balanced refs.
    #[test]
    fn begin_park_shortcuts_an_entry_already_filed_on_disk() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-filed-shortcut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 4).unwrap();
        let ids = [1i32, 2, 3, 4];
        let a = s.save(slot, Box::new(TierBlob), &ids, 0, 1).unwrap().unwrap();
        let key_a = s.index.entry(a).key;
        s.evict(a).unwrap();
        s.settle_all().unwrap();
        assert_eq!(s.stats.parks, 1);
        assert!(s.pending.is_empty());
        assert!(!s.index.entry(a).ram && s.index.entry(a).extra.file);
        let (rec_a, disk_used, disk_writes) = {
            let d = s.disk.as_ref().unwrap();
            assert_eq!(d.by_key.len(), 1);
            let rec = *d.by_key.get(&key_a).unwrap();
            assert_eq!(d.recs[rec as usize].refs, 0);
            (rec, d.used, d.stats.writes)
        };
        // Restore the parked entry into a slot, then re-save the same prompt.
        let target = s.pool.new_slot(32).unwrap();
        s.pool.reserve(target, Some(4));
        let restore = s.begin_restore(a, target).unwrap();
        let got = s.settle(restore).unwrap().unwrap();
        assert_eq!(got.blobs.len(), 1);
        assert_eq!(s.stats.hits_disk, 1);
        assert_eq!(
            s.pool.slot(target).origin,
            Some(crate::session_pool::Origin { key: key_a, pages: 1 })
        );
        let again = s.save(target, Box::new(TierBlob), &ids, 0, 1).unwrap().unwrap();
        assert_eq!(again, a);
        assert!(s.index.entry(a).ram && s.index.entry(a).extra.file);
        assert_eq!(s.index.entry(a).extra.job, None);
        let entry_used = s.index.entry(a).extra.used;
        // Evict must leave RAM through the filed shortcut: no new disk record,
        // no write, no park counted.
        s.evict(a).unwrap();
        assert!(s.pending.is_empty());
        let e = s.index.entry(a);
        assert!(e.live && !e.ram && e.extra.file);
        assert_eq!(e.extra.job, None);
        assert_eq!(e.extra.used, entry_used);
        assert_eq!(s.stats.parks, 1);
        let d = s.disk.as_ref().unwrap();
        assert_eq!(d.by_key.len(), 1);
        assert_eq!(d.by_key.get(&key_a).copied(), Some(rec_a));
        assert_eq!(d.recs[rec_a as usize].refs, 0);
        assert_eq!(d.used, disk_used);
        assert_eq!(d.stats.writes, disk_writes);
        drop(s);
        cleanup_tier_dir(&root);
    }

    /// Mirrors upstream `store.zig:141-145` (`store_failure_test.zig:156`):
    /// `deinit` releases every live entry's bounded state exactly once and
    /// drops its pool pages after pending jobs are discarded, and a repeated
    /// `deinit` neither double-releases nor panics.
    #[test]
    fn deinit_releases_live_entries_bounded_state_once() {
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            16,
            1,
            0,
        )
        .unwrap();
        let root = std::env::temp_dir().join(format!("tf-store-deinit-release-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.to_string_lossy().into_owned();
        let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
            root: &root_text,
            world: 1,
            min_tokens: 0,
            ..crate::session_disk::Options::default()
        })
        .unwrap();
        let mut s = Store::new(pool, Policy { async_io: true, ..Policy::default() })
            .with_tier(disk)
            .with_pages(Box::new(TierNoStore));
        let slot = s.pool.new_slot(32).unwrap();
        s.pool.ensure(slot, 8).unwrap();
        let rel_a = std::rc::Rc::new(std::cell::Cell::new(0));
        let rel_b = std::rc::Rc::new(std::cell::Cell::new(0));
        let a = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_a) }),
                &[1, 2, 3, 4],
                0,
                1,
            )
            .unwrap()
            .unwrap();
        // One live entry holds a queued park when deinit runs.
        s.evict(a).unwrap();
        assert_eq!(s.pending.len(), 1);
        let b = s
            .save(
                slot,
                Box::new(CountBounded { nbytes: 4, released: std::rc::Rc::clone(&rel_b) }),
                &[5, 6, 7, 8],
                0,
                1,
            )
            .unwrap()
            .unwrap();
        assert_eq!(s.ram_count, 2);
        assert_eq!(s.bounded_total, 8);
        s.deinit();
        assert!(s.pending.is_empty());
        assert_eq!(rel_a.get(), 1);
        assert_eq!(rel_b.get(), 1);
        for id in [a, b] {
            let e = s.index.entry(id);
            assert!(e.extra.bounded.is_none());
            assert!(e.extra.pages.is_empty());
            assert_eq!(e.extra.job, None);
        }
        for (pg, (&refs, &slot_refs)) in s
            .pool
            .book
            .refs
            .iter()
            .zip(s.pool.book.slot_refs.iter())
            .enumerate()
        {
            if pg != s.pool.book.null_page as usize {
                assert_eq!(refs, slot_refs, "page {pg}");
            }
        }
        // A repeated deinit is idempotent: no double release or borrow panic.
        s.deinit();
        assert_eq!(rel_a.get(), 1);
        assert_eq!(rel_b.get(), 1);
        cleanup_tier_dir(&root);
    }


    // ---- Host store tier walks mirrored from zig/src/sessions/store_test.zig ----

    static WALK_FAMS: [crate::session_pool::Family<'static>; 3] = [
        crate::session_pool::Family { name: "comp.2", ratio: 2, row_bytes: 584, split: true },
        crate::session_pool::Family { name: "index_k.2", ratio: 2, row_bytes: 132, split: false },
        crate::session_pool::Family { name: "comp.20", ratio: 1, row_bytes: 584, split: true },
    ];
    const WALK_PAGE: u32 = 64;

    /// Shared host pages: the store holds the PageStore box and the test's
    /// `WalkRank` keeps the same host tensors for direct row writes/checks
    /// (upstream `Rank.host` is a borrowed pointer into the store's bytes).
    struct WalkHost(std::rc::Rc<std::cell::RefCell<crate::session_pagestore::HostPool<'static>>>);

    impl PageStore for WalkHost {
        fn read(&mut self, fam: u32, pages: &[u32], dst: &mut [u8]) -> Result<(), crate::session_pagestore::Error> {
            self.0.borrow_mut().read(fam, pages, dst)
        }
        fn write(&mut self, fam: u32, pages: &[u32], src: &[u8]) -> Result<(), crate::session_pagestore::Error> {
            self.0.borrow_mut().write(fam, pages, src)
        }
        fn copy_page(&mut self, fam: u32, src: u32, dst: u32) -> Result<(), crate::session_pagestore::Error> {
            self.0.borrow_mut().copy_page(fam, src, dst)
        }
        fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> {
            self.0.borrow_mut().fence()
        }
        fn wait_fence(&mut self, token: u64) -> Result<(), crate::session_pagestore::Error> {
            self.0.borrow_mut().wait_fence(token)
        }
        fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> {
            self.0.borrow_mut().publish()
        }
    }

    /// Upstream `store_test.zig HostBounded`: 3000 bytes naming chat+pos,
    /// one "rings" blob, logical charge 3000 for split worlds.
    struct WalkBound {
        bytes: Vec<u8>,
    }

    impl WalkBound {
        fn make(chat: u32, pos: u64) -> Box<dyn Bounded> {
            let mut bytes = vec![0u8; 3000];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = i
                    .wrapping_add((chat as usize).wrapping_mul(17))
                    .wrapping_add(pos as usize) as u8;
            }
            Box::new(WalkBound { bytes })
        }
    }

    impl Bounded for WalkBound {
        fn nbytes(&self) -> u64 {
            self.bytes.len() as u64
        }
        fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
            Ok(vec![OwnedBlob { name: "rings".into(), bytes: self.bytes.clone() }])
        }
        fn release(&mut self) {}
        fn logical_bytes(&self) -> Option<u64> {
            Some(3000)
        }
    }

    /// One rank: its pool, host pages, tier and store (upstream `Rank`).
    struct WalkRank<'a> {
        store: Store<'a>,
        host: std::rc::Rc<std::cell::RefCell<crate::session_pagestore::HostPool<'static>>>,
    }

    impl<'a> WalkRank<'a> {
        fn new(root: &'a str, world: u32, rank: u32, policy: Policy) -> WalkRank<'a> {
            let pool = crate::session_pool::Pool::init(
                crate::session_pool::Layout { families: &WALK_FAMS, page: WALK_PAGE },
                96 * u64::from(WALK_PAGE),
                world,
                rank,
            )
            .unwrap();
            let host = std::rc::Rc::new(std::cell::RefCell::new(
                crate::session_pagestore::HostPool::init(&pool),
            ));
            let disk = crate::session_disk::Disk::open(crate::session_disk::Options {
                root,
                compat: [7; 16],
                rank,
                world,
                chunk: 64 << 10,
                staging: 4,
                lanes: 2,
                min_tokens: 1,
                ..crate::session_disk::Options::default()
            })
            .unwrap();
            let store = Store::new(pool, policy)
                .with_tier(disk)
                .with_pages(Box::new(WalkHost(std::rc::Rc::clone(&host))));
            WalkRank { store, host }
        }

        fn deinit(&mut self) {
            self.store.deinit();
        }

        /// Writes a chat's rows at logical pages `from_page..` exactly as
        /// upstream `Rank.write` does: a function of (chat, k, family).
        fn write(&mut self, slot: u32, chat: u32, from_page: u32) {
            let pages = self.store.pool.slot(slot).mapped().to_vec();
            let book = &self.store.pool.book;
            let mut host = self.host.borrow_mut();
            for (k, &pg) in pages.iter().enumerate().skip(from_page as usize) {
                for (fi, f) in WALK_FAMS.iter().enumerate() {
                    if f.split && !book.owns(pg) {
                        continue;
                    }
                    let fp = book.family_page(*f, pg);
                    let v = host.page_of(fi as u32, fp);
                    for (i, b) in v.iter_mut().enumerate() {
                        *b = i
                            .wrapping_mul(13)
                            .wrapping_add(k.wrapping_mul(101))
                            .wrapping_add((chat as usize).wrapping_mul(7))
                            .wrapping_add(fi) as u8;
                    }
                }
            }
        }

        /// Verifies every stored row below `pos` equals `write`.
        fn check(&mut self, slot: u32, chat: u32, pos: u64) {
            let n = crate::session_pool::pages_for(pos, WALK_PAGE) as usize;
            let pages = self.store.pool.slot(slot).mapped().to_vec();
            let book = &self.store.pool.book;
            let mut host = self.host.borrow_mut();
            for (k, &pg) in pages[..n].iter().enumerate() {
                for (fi, f) in WALK_FAMS.iter().enumerate() {
                    if f.split && !book.owns(pg) {
                        continue;
                    }
                    let fp = book.family_page(*f, pg);
                    let rows = if k + 1 == n && pos % u64::from(WALK_PAGE) != 0 {
                        ((pos % u64::from(WALK_PAGE)) as usize / f.ratio as usize) * f.row_bytes as usize
                    } else {
                        f.page_bytes(WALK_PAGE) as usize
                    };
                    let v = host.page_of(fi as u32, fp);
                    for (i, &got) in v[..rows].iter().enumerate() {
                        let want = i
                            .wrapping_mul(13)
                            .wrapping_add(k.wrapping_mul(101))
                            .wrapping_add((chat as usize).wrapping_mul(7))
                            .wrapping_add(fi) as u8;
                        assert_eq!(got, want, "chat {chat} page {k} fam {fi} byte {i}");
                    }
                }
            }
        }
    }

    fn walk_chat_ids(chat: u32, n: usize) -> Vec<i32> {
        (0..n).map(|i| (chat * 100_000 + i as u32) as i32).collect()
    }

    /// Prefill or resume a chat to `ids.len()` in `slot`, save, free the slot,
    /// enforce residency; returns the tier it resumed from (upstream `turn`).
    fn walk_turn(r: &mut WalkRank<'_>, slot: u32, chat: u32, ids: &[i32]) -> &'static str {
        let mut tier = "fresh";
        let mut from: u32 = 0;
        if let Some(hit) = r.store.find(1, ids) {
            if hit.ram {
                let b = r.store.restore_ram(hit.id, slot).unwrap();
                assert_eq!(b.nbytes(), 3000);
                tier = "ram";
            } else {
                let j = r.store.begin_restore(hit.id, slot).unwrap();
                let got = r.store.settle(j).unwrap().unwrap();
                assert_eq!(
                    got.blobs[0].bytes[0],
                    ((chat as u64).wrapping_mul(17).wrapping_add(hit.pos) & 0xff) as u8
                );
                tier = "disk";
            }
            r.check(slot, chat, hit.pos);
            from = (hit.pos / u64::from(WALK_PAGE)) as u32;
        }
        r.store.pool.ensure(slot, ids.len() as u64).unwrap();
        r.write(slot, chat, from);
        let _ = r.store.save(slot, WalkBound::make(chat, ids.len() as u64), ids, 1, 0).unwrap();
        r.store.pool.release_all(slot).unwrap();
        r.store.enforce().unwrap();
        r.store.settle_all().unwrap();
        tier
    }

    static NEXT_WALK_ROOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    fn walk_root(tag: &str) -> (std::path::PathBuf, String) {
        let root = std::env::temp_dir().join(format!(
            "tf-walk-{tag}-{}-{}",
            std::process::id(),
            NEXT_WALK_ROOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let text = root.to_string_lossy().into_owned();
        (root, text)
    }

    /// Upstream `scenario`: two chats over turns, parks, delta, dropped older
    /// turn, bit-identical restores; returns the decision/page trace.
    fn walk_scenario(root: &str, world: u32, rank: u32, async_io: bool) -> Vec<u64> {
        let mut r = WalkRank::new(
            root,
            world,
            rank,
            Policy { chats: Some(1), async_io, ..Policy::default() },
        );
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 20 * WALK_PAGE as usize);
        let b = walk_chat_ids(2, 20 * WALK_PAGE as usize);
        let n = WALK_PAGE as usize;
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..5 * n + 10]), "fresh");
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..8 * n + 3]), "ram");
        assert_eq!(r.store.stats.parks, 0);
        assert_eq!(walk_turn(&mut r, slot, 2, &b[..6 * n]), "fresh");
        assert_eq!(r.store.stats.parks, 1);
        assert_eq!(r.store.stats.drops, 1);
        assert_eq!(r.store.resident().0, 1);
        let whole = r.store.disk.as_ref().unwrap().used;
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..12 * n + 40]), "disk");
        assert_eq!(r.store.stats.parks, 2);
        let before = r.store.disk.as_ref().unwrap().used;
        assert_eq!(walk_turn(&mut r, slot, 2, &b[..9 * n]), "disk");
        assert_eq!(r.store.stats.parks, 3);
        assert_eq!(r.store.stats.delta_parks, 1);
        assert!(r.store.disk.as_ref().unwrap().used - before < whole);
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..15 * n]), "disk");
        assert_eq!(r.store.stats.hits_disk, 3);
        let mut trace = vec![
            r.store.stats.parks,
            r.store.stats.delta_parks,
            r.store.stats.drops,
            r.store.stats.covered_drops,
            r.store.stats.hits_ram,
            r.store.stats.hits_disk,
            u64::from(r.store.pool.book.free_pages()),
            u64::from(r.store.pool.book.entry_only),
        ];
        let mut id = r.store.oldest;
        while id != NONE {
            let e = r.store.entry(id);
            for &pg in &e.extra.pages {
                trace.push(u64::from(pg));
            }
            id = e.extra.newer;
        }
        r.deinit();
        trace
    }

    /// Upstream `restart`: a new process on the same tier finds every file and
    /// resumes chat 1 through its delta chain (split worlds refuse single-rank
    /// reconcile before scanning or mutating).
    fn walk_restart(root: &str, world: u32, rank: u32) {
        let mut r = WalkRank::new(
            root,
            world,
            rank,
            Policy { chats: Some(1), ..Policy::default() },
        );
        if world > 1 {
            let err = r.store.reconcile().unwrap_err();
            assert!(err.to_string().contains("SplitReconcileRequiresPeer"), "unexpected error: {err}");
            assert!(matches!(
                crate::session_reconcile::reconcile(&mut r.store, None),
                Err(crate::session_reconcile::Error::SplitReconcileRequiresPeer)
            ));
            r.deinit();
            return;
        }
        assert_eq!(r.store.reconcile().unwrap(), 4);
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 20 * WALK_PAGE as usize);
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..16 * WALK_PAGE as usize]), "disk");
        assert_eq!(r.store.stats.hits_disk, 1);
        r.deinit();
    }

    /// Mirrors `store_test.zig:193` "chats over turns: residency to NVMe, bit-identical
    /// resumes, deltas, older turns dropped (sync and async)".
    #[test]
    fn chats_over_turns_residency_to_nvme_bit_identical_resumes_deltas_older_turns_dropped_sync_and_async() {
        let (root0, r0) = walk_root("chats-sync");
        let t0 = walk_scenario(&r0, 1, 0, false);
        walk_restart(&r0, 1, 0);
        let (root1, r1) = walk_root("chats-async");
        let t1 = walk_scenario(&r1, 1, 0, true);
        assert_eq!(t0, t1, "the async inline-deferred tier changes when bytes move, not what is decided");
        cleanup_tier_dir(&root0);
        cleanup_tier_dir(&root1);
    }

    struct ReplayShared {
        header: [u8; 4],
        cands: Vec<u8>,
        keys: Vec<Digest>,
    }

    struct ReplayPeer {
        rank: u32,
        world: u32,
        shared: std::rc::Rc<std::cell::RefCell<ReplayShared>>,
        deleted: Option<Digest>,
    }

    impl crate::session_reconcile::Peer for ReplayPeer {
        fn rank(&self) -> u32 {
            self.rank
        }
        fn world(&self) -> u32 {
            self.world
        }
        fn broadcast(&mut self, buf: &mut [u8]) -> Result<(), crate::session_reconcile::TransportError> {
            let mut sh = self.shared.borrow_mut();
            if self.rank == 0 {
                if buf.len() == 4 {
                    sh.header.copy_from_slice(buf);
                } else {
                    sh.cands = buf.to_vec();
                    let sz = std::mem::size_of::<crate::session_reconcile::Candidate>();
                    assert_eq!(sz, 64);
                    let mut keys = Vec::new();
                    for c in sh.cands.chunks_exact(sz) {
                        let mut key = [0u8; 16];
                        key.copy_from_slice(&c[..16]);
                        keys.push(key);
                    }
                    sh.keys = keys;
                }
            } else if buf.len() == 4 {
                buf.copy_from_slice(&sh.header);
            } else {
                assert_eq!(buf.len(), sh.cands.len());
                buf.copy_from_slice(&sh.cands);
            }
            Ok(())
        }
        fn all_and(&mut self, vals: &mut [u8]) -> Result<(), crate::session_reconcile::TransportError> {
            let sh = self.shared.borrow();
            for (i, v) in vals.iter_mut().enumerate() {
                let key = sh.keys.get(i).copied().unwrap_or([0; 16]);
                if self.deleted == Some(key) {
                    *v = 0;
                }
            }
            Ok(())
        }
    }

    /// Single-process deterministic transport replay for the split restart: the
    /// upstream `TestHub` threads cannot move Rust's `!Send` Store, so rank 0
    /// records its broadcast and rank 1 copies it; the only per-rank difference
    /// is a shard file deleted on rank 1 (its key votes 0 on every rank).
    fn walk_split_reconcile(r0: &mut WalkRank<'_>, r1: &mut WalkRank<'_>, deleted: Option<Digest>) -> (u32, u32) {
        let shared = std::rc::Rc::new(std::cell::RefCell::new(ReplayShared {
            header: [0; 4],
            cands: Vec::new(),
            keys: Vec::new(),
        }));
        let mut p0 = ReplayPeer { rank: 0, world: 2, shared: std::rc::Rc::clone(&shared), deleted };
        let c0 = crate::session_reconcile::reconcile(&mut r0.store, Some(&mut p0)).unwrap();
        let mut p1 = ReplayPeer { rank: 1, world: 2, shared: std::rc::Rc::clone(&shared), deleted };
        let c1 = crate::session_reconcile::reconcile(&mut r1.store, Some(&mut p1)).unwrap();
        (c0, c1)
    }

    fn parse_tfs_key(name: &str) -> Digest {
        let stem = name.strip_suffix(".tfs").expect("tfs name");
        let mut key = [0u8; 16];
        for (i, b) in key.iter_mut().enumerate() {
            *b = u8::from_str_radix(&stem[2 * i..2 * i + 2], 16).expect("hex key");
        }
        key
    }

    /// Mirrors `store_test.zig:211` "two split ranks make the same decisions on
    /// the same calls and each restores its own rows" plus `restartSplit`'s
    /// two-rank row/restore and shard-drop checks (transport replay adapts the
    /// threaded TestHub because Store is !Send; labelled host adaptation).
    #[test]
    fn two_split_ranks_make_same_decisions_restore_own_rows_and_drop_unshared_shards() {
        let (root, root_text) = walk_root("split");
        let t0 = walk_scenario(&root_text, 2, 0, false);
        let t1 = walk_scenario(&root_text, 2, 1, true);
        walk_restart(&root_text, 2, 0);
        walk_restart(&root_text, 2, 1);
        assert_eq!(t0, t1);

        let a = walk_chat_ids(1, 20 * WALK_PAGE as usize);
        {
            let mut r0 = WalkRank::new(&root_text, 2, 0, Policy { chats: Some(1), ..Policy::default() });
            let mut r1 = WalkRank::new(&root_text, 2, 1, Policy { chats: Some(1), ..Policy::default() });
            assert_eq!(walk_split_reconcile(&mut r0, &mut r1, None), (4, 4));
            assert_eq!(r0.store.disk.as_ref().unwrap().used, r1.store.disk.as_ref().unwrap().used);
            for r in [&mut r0, &mut r1] {
                let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
                assert_eq!(walk_turn(r, slot, 1, &a[..16 * WALK_PAGE as usize]), "disk");
                assert_eq!(r.store.stats.hits_disk, 1);
            }
            r0.deinit();
            r1.deinit();
        }

        // Delete one shard on rank 1 only: the next restart must drop it (and
        // any dependent delta) on every rank.
        let mut r0 = WalkRank::new(&root_text, 2, 0, Policy { chats: Some(1), ..Policy::default() });
        let mut r1 = WalkRank::new(&root_text, 2, 1, Policy { chats: Some(1), ..Policy::default() });
        let mut deleted = None;
        let dir = r1.store.disk.as_ref().unwrap().dir.path().to_path_buf();
        for ent in std::fs::read_dir(&dir).unwrap() {
            let ent = ent.unwrap();
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tfs") {
                deleted = Some(parse_tfs_key(&name));
                std::fs::remove_file(ent.path()).unwrap();
                break;
            }
        }
        let deleted = deleted.expect("a .tfs shard to delete");
        let (c0, c1) = walk_split_reconcile(&mut r0, &mut r1, Some(deleted));
        assert!(c0 < 4 && c1 == c0, "counts {c0} {c1}");
        assert_eq!(r0.store.disk.as_ref().unwrap().used, r1.store.disk.as_ref().unwrap().used);
        r0.deinit();
        r1.deinit();
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:384` "two split ranks trim the same NVMe files:
    /// the budget counts a file alike on every rank".
    #[test]
    fn two_split_ranks_trim_the_same_nvme_files_and_trace_equal() {
        let (root, root_text) = walk_root("trim");
        let trace = |root: &str, rank: u32| -> Vec<u64> {
            let mut r = WalkRank::new(
                root,
                2,
                rank,
                Policy { chats: Some(1), skip_covered: false, delta: false, ..Policy::default() },
            );
            r.store.disk.as_mut().unwrap().opts.budget = 400 << 10;
            let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
            let mut trace = Vec::new();
            for chat in 1..=16u32 {
                let pages = 3 + 2 * (chat % 3);
                let ids = walk_chat_ids(chat, pages as usize * WALK_PAGE as usize);
                assert_eq!(walk_turn(&mut r, slot, chat, &ids), "fresh");
                trace.extend_from_slice(&[
                    u64::from(chat),
                    r.store.disk.as_ref().unwrap().used,
                    r.store.disk.as_ref().unwrap().stats.evicted,
                    r.store.stats.parks,
                ]);
                let mut id = r.store.disk.as_ref().unwrap().oldest;
                while id != crate::session_disk::NONE {
                    let rec = &r.store.disk.as_ref().unwrap().recs[id as usize];
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&rec.key[..8]);
                    trace.push(u64::from_le_bytes(b));
                    id = rec.newer;
                }
                for e in 0..r.store.index.entries.len() {
                    let x = r.store.entry(e as u32);
                    if x.live {
                        trace.extend_from_slice(&[
                            u64::from(e as u32),
                            x.pos,
                            u64::from(x.ram),
                            u64::from(x.extra.file),
                        ]);
                    }
                }
            }
            assert!(r.store.disk.as_ref().unwrap().stats.evicted >= 8);
            assert!(r.store.disk.as_ref().unwrap().used <= r.store.disk.as_ref().unwrap().opts.budget);
            r.deinit();
            trace
        };
        let t0 = trace(&root_text, 0);
        let t1 = trace(&root_text, 1);
        assert_eq!(t0, t1);
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:399` "holds: an entry by its id, position and key".
    #[test]
    fn holds_checks_an_entry_by_id_position_and_key() {
        let (root, root_text) = walk_root("holds");
        let mut r = WalkRank::new(&root_text, 1, 0, Policy::default());
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 4 * WALK_PAGE as usize);
        r.store.pool.ensure(slot, a.len() as u64).unwrap();
        r.write(slot, 1, 0);
        let id = r.store.save(slot, WalkBound::make(1, a.len() as u64), &a, 1, 0).unwrap().unwrap();
        r.store.pool.release_all(slot).unwrap();
        let e = r.store.entry(id);
        let (pos, key) = (e.pos, e.key);
        let mut other = key;
        other[0] = other[0].wrapping_add(1);
        assert!(r.store.index.holds(id, pos, &key));
        assert!(!r.store.index.holds(id, pos - 1, &key));
        assert!(!r.store.index.holds(id, pos, &other));
        assert!(!r.store.index.has(id + 1000) && !r.store.index.holds(id + 1000, pos, &key));
        r.store.drop(id).unwrap();
        assert!(!r.store.index.holds(id, pos, &key));
        r.deinit();
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:428` "wrong same-length RAM entry and absent id
    /// are refused before slot mutation": `Want::check` over the real store
    /// index, then a successful restore.
    #[test]
    fn want_check_refuses_wrong_same_length_ram_entry_edited_key_and_absent_id_then_restores() {
        use crate::restore::Want;
        let (root, root_text) = walk_root("wrong-ram");
        let mut r = WalkRank::new(&root_text, 1, 0, Policy::default());
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 4 * WALK_PAGE as usize + 1);
        let b = walk_chat_ids(2, a.len());
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..a.len() - 1]), "fresh");
        let hit = r.store.find(1, &a).unwrap();
        let original = r.store.entry(hit.id).key;
        let want = Want { pos: hit.pos, key: original };
        assert_eq!(walk_turn(&mut r, slot, 2, &b[..b.len() - 1]), "fresh");
        let other = r.store.find(1, &b).unwrap();
        assert!(other.ram && other.pos == hit.pos);
        assert_eq!(want.check(&r.store.index, other.id), Err(crate::restore::RestoreError::NotTheEntry));
        let other_key = r.store.entry(other.id).key;
        r.store.index.entries[hit.id as usize].key = other_key;
        assert_eq!(want.check(&r.store.index, hit.id), Err(crate::restore::RestoreError::NotTheEntry));
        r.store.index.entries[hit.id as usize].key = original;
        assert_eq!(want.check(&r.store.index, other.id + 1000), Err(crate::restore::RestoreError::NotTheEntry));
        assert_eq!(r.store.pool.slot(slot).len, 0);
        assert_eq!(want.check(&r.store.index, hit.id), Ok(()));
        let _ = r.store.restore_ram(hit.id, slot).unwrap();
        r.check(slot, 1, hit.pos);
        r.store.pool.release_all(slot).unwrap();
        r.deinit();
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:486` "find names its miss: cold, prompt_changed,
    /// ends_inside, between_marks, and removed entries" end to end.
    #[test]
    fn find_names_every_miss_reason_end_to_end() {
        let (root, root_text) = walk_root("miss-reasons");
        let mut r = WalkRank::new(&root_text, 1, 0, Policy::default());
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 10 * WALK_PAGE as usize);
        let b = walk_chat_ids(2, 300);

        assert!(r.store.find(1, &a[..4 * WALK_PAGE as usize + 40]).is_none());
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::Cold, 0, 0)
        );
        let _ = walk_turn(&mut r, slot, 1, &a[..300]);
        assert!(r.store.find(1, &b).is_none());
        assert_eq!(r.store.last.reason, Reason::Cold);
        assert_eq!(r.store.find(1, &a[..350]).unwrap().pos, 300);
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::None, 300, 300)
        );
        assert!(r.store.find(1, &a[..280]).is_none());
        assert_eq!((r.store.last.reason, r.store.last.shared), (Reason::EndsInside, 280));
        let mut p = a[..350].to_vec();
        p[200] = -1;
        assert!(r.store.find(1, &p).is_none());
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::PromptChanged, 3 * WALK_PAGE, 0)
        );
        let _ = walk_turn(&mut r, slot, 1, &a[..600]);
        assert_eq!(r.store.find(1, &a[..500]).unwrap().pos, 300);
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::BetweenMarks, 7 * WALK_PAGE, 300)
        );
        let e600 = r.store.find(1, &a[..620]).unwrap();
        r.store.drop(e600.id).unwrap();
        assert_eq!(r.store.find(1, &a[..640]).unwrap().pos, 300);
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::Evicted, 600, 300)
        );
        let _ = walk_turn(&mut r, slot, 1, &a[..280]);
        let e1 = r.store.find(1, &a[..281]).unwrap();
        r.store.evict(e1.id).unwrap();
        assert_eq!(r.store.stats.covered_drops, 1);
        let e2 = r.store.find(1, &a[..301]).unwrap();
        r.store.drop(e2.id).unwrap();
        let mut pd = a[..320].to_vec();
        pd[280] = -1;
        assert!(r.store.find(1, &pd).is_none());
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::NotKept, 280, 0)
        );
        let _ = walk_turn(&mut r, slot, 1, &a[..600]);
        let e3 = r.store.find(1, &a[..601]).unwrap();
        let token = r.store.begin_park(e3.id).unwrap().unwrap();
        r.store.settle_park(token).unwrap();
        r.store.forget(e3.id).unwrap();
        assert!(r.store.find(1, &a[..640]).is_none());
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::Expired, 600, 0)
        );
        r.deinit();
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:560` "find names its miss: a hit under a kept
    /// entry that holds the whole prompt is ends_inside".
    #[test]
    fn find_names_ends_inside_under_a_hit_that_holds_the_whole_prompt() {
        let (root, root_text) = walk_root("miss-inside-over-hit");
        let mut r = WalkRank::new(&root_text, 1, 0, Policy::default());
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 10 * WALK_PAGE as usize);
        let _ = walk_turn(&mut r, slot, 1, &a[..300]);
        let _ = walk_turn(&mut r, slot, 1, &a[..310]);
        assert_eq!(r.store.find(1, &a[..305]).unwrap().pos, 300);
        assert_eq!(
            (r.store.last.reason, r.store.last.shared, r.store.last.resumed),
            (Reason::EndsInside, 305, 300)
        );
        r.deinit();
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:295` "historyOf: a RAM entry's ids come from the
    /// index, an NVMe entry's only from the prompt that names it".
    #[test]
    fn history_of_reads_ram_ids_and_checks_nvme_prompt_prefix_end_to_end() {
        let (root, root_text) = walk_root("history");
        let mut r = WalkRank::new(&root_text, 1, 0, Policy { chats: Some(1), ..Policy::default() });
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let a = walk_chat_ids(1, 8 * WALK_PAGE as usize);
        let b = walk_chat_ids(2, 8 * WALK_PAGE as usize);
        let n = 5 * WALK_PAGE as usize + 10;
        assert_eq!(walk_turn(&mut r, slot, 1, &a[..n]), "fresh");
        let hit = r.store.find(1, &a[..n + 1]).unwrap();
        assert!(hit.ram && hit.pos == n as u64);
        let mut out = vec![0i32; n];
        r.store.history_of(hit.id, None, &mut out).unwrap();
        assert_eq!(out, a[..n]);
        let mut short = vec![0i32; n - 1];
        assert_eq!(r.store.history_of(hit.id, None, &mut short), Err(HistoryError::BadLength));
        assert_eq!(walk_turn(&mut r, slot, 2, &b[..6 * WALK_PAGE as usize]), "fresh");
        let parked = r.store.find(1, &a[..n + 1]).unwrap();
        assert!(!parked.ram && parked.pos == n as u64);
        assert_eq!(r.store.history_of(parked.id, None, &mut out), Err(HistoryError::NotInRam));
        out.fill(0);
        r.store.history_of(parked.id, Some(&a), &mut out).unwrap();
        assert_eq!(out, a[..n]);
        assert_eq!(
            r.store.history_of(parked.id, Some(&b[..n]), &mut out),
            Err(HistoryError::NotTheEntry)
        );
        let mut edited = a[..n].to_vec();
        edited[n - 1] += 1;
        assert_eq!(
            r.store.history_of(parked.id, Some(&edited), &mut out),
            Err(HistoryError::NotTheEntry)
        );
        assert_eq!(
            r.store.history_of(parked.id, Some(&a[..n - 1]), &mut out),
            Err(HistoryError::BadLength)
        );
        r.deinit();
        cleanup_tier_dir(&root);
    }

    /// Mirrors `store_test.zig:334` "zero chat or byte budgets evict idle
    /// residency while null remains unlimited".
    #[test]
    fn zero_chat_or_byte_budgets_evict_idle_residency_while_null_stays_unlimited() {
        let (root, root_text) = walk_root("zero-budget");
        let mut r = WalkRank::new(&root_text, 1, 0, Policy::default());
        let slot = r.store.pool.new_slot(64 * u64::from(WALK_PAGE)).unwrap();
        let ids = walk_chat_ids(1, 5 * WALK_PAGE as usize);
        let _ = walk_turn(&mut r, slot, 1, &ids);
        assert_eq!(r.store.resident().0, 1);
        r.store.policy.chats = Some(0);
        assert_eq!(r.store.enforce().unwrap(), 1);
        assert_eq!(r.store.resident().0, 0);
        r.store.policy.chats = None;
        let _ = walk_turn(&mut r, slot, 1, &ids);
        assert!(r.store.resident().1 > 0);
        r.store.policy.resident_bytes = Some(0);
        assert_eq!(r.store.enforce().unwrap(), 1);
        assert_eq!(r.store.resident().1, 0);
        r.deinit();
        cleanup_tier_dir(&root);
    }

    struct CopyFailStore {
        fail: std::rc::Rc<std::cell::Cell<bool>>,
        copies: std::rc::Rc<std::cell::Cell<u32>>,
    }

    impl PageStore for CopyFailStore {
        fn read(&mut self, _: u32, _: &[u32], _: &mut [u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn write(&mut self, _: u32, _: &[u32], _: &[u8]) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn copy_page(&mut self, _: u32, _: u32, _: u32) -> Result<(), crate::session_pagestore::Error> {
            self.copies.set(self.copies.get() + 1);
            if self.fail.get() {
                return Err(crate::session_pagestore::Error::Backend("CopyFailed".into()));
            }
            Ok(())
        }
        fn fence(&mut self) -> Result<u64, crate::session_pagestore::Error> {
            Ok(0)
        }
        fn wait_fence(&mut self, _: u64) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
        fn publish(&mut self) -> Result<(), crate::session_pagestore::Error> {
            Ok(())
        }
    }

    fn restore_failure(copy: bool) {
        let fams = [crate::session_pool::Family { name: "kv", ratio: 1, row_bytes: 8, split: false }];
        let pool = crate::session_pool::Pool::init(
            crate::session_pool::Layout { families: &fams, page: 4 },
            64,
            1,
            0,
        )
        .unwrap();
        let fail = std::rc::Rc::new(std::cell::Cell::new(false));
        let copies = std::rc::Rc::new(std::cell::Cell::new(0));
        let released = std::rc::Rc::new(std::cell::Cell::new(0u32));
        let mut s = Store::new(pool, Policy::default()).with_pages(Box::new(CopyFailStore {
            fail: std::rc::Rc::clone(&fail),
            copies: std::rc::Rc::clone(&copies),
        }));
        let src = s.pool.new_slot(8).unwrap();
        let dst = s.pool.new_slot(if copy { 8 } else { 4 }).unwrap();
        let retry = s.pool.new_slot(8).unwrap();
        s.pool.ensure(src, 5).unwrap();
        let id = s
            .save(
                src,
                Box::new(CountBounded { nbytes: 8, released: std::rc::Rc::clone(&released) }),
                &[1, 2, 3, 4, 5],
                1,
                0,
            )
            .unwrap()
            .unwrap();
        s.pool.release_all(src).unwrap();
        let free = s.pool.book.free_pages();
        let available = s.pool.book.available();
        fail.set(copy);
        let err = match s.restore_ram(id, dst) {
            Ok(_) => panic!("restore should fail"),
            Err(e) => e,
        };
        if copy {
            assert!(matches!(err, RestoreError::Pages(crate::session_pagestore::Error::Backend(_))), "unexpected: {err}");
            assert_eq!(copies.get(), 1);
        } else {
            assert!(matches!(err, RestoreError::Pool(crate::session_pool::Error::PastCapacity)), "unexpected: {err}");
        }
        assert_eq!(s.pool.slot(dst).len, 0);
        assert_eq!(s.pool.book.free_pages(), free);
        assert_eq!(s.pool.book.available(), available);
        for &pg in &s.entry(id).extra.pages {
            assert_eq!(s.pool.book.holders(pg), 1);
        }
        fail.set(false);
        let _ = s.restore_ram(id, retry).unwrap();
        assert_eq!(s.pool.slot(retry).len, 2);
        s.pool.release_all(retry).unwrap();
        assert_eq!(s.pool.book.free_pages(), free);
        assert_eq!(released.get(), 0);
        s.drop(id).unwrap();
        assert_eq!(released.get(), 1);
    }

    /// Mirrors `store_failure_test.zig:210` "Ownership rollback: restore copy
    /// failure returns its temporary page".
    #[test]
    fn restore_copy_failure_returns_its_temporary_page_and_slot_pages() {
        restore_failure(true);
    }

    /// Mirrors `store_failure_test.zig:213` "Ownership rollback: restore push
    /// failure returns its temporary page".
    #[test]
    fn restore_push_failure_returns_its_temporary_page_and_slot_pages() {
        restore_failure(false);
    }

}
    /// The port adds this walk: a store keeps nothing without page room, and
    /// a page-only store needs no snapshot room.
    #[test]
    fn on_needs_page_room_and_snapshot_room_unless_page_only() {
        use crate::session_pool::{Layout, Pool};
        let fams: [crate::session_pool::Family; 0] = [];
        let pool = Pool::init(Layout { families: &fams, page: 4 }, 16, 1, 0).unwrap();
        let mut s = Store::new(pool, Policy::default());
        assert!(!s.on());
        s.limits.pages = 1;
        assert!(!s.on());
        s.limits.snaps = 1;
        assert!(s.on());
        s.limits.snaps = 0;
        s.page_only = true;
        assert!(s.on());
        s.limits.pages = 0;
        assert!(!s.on());
    }

